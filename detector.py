"""
detector.py — YOLOv10-based Violation Detector
================================================
Detects:
  - No Helmet violations on motorcycles/scooters
  - 3-Seater (overcrowding) violations on two-wheelers

Depends on: ultralytics (YOLOv10), OpenCV, NumPy
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# ─── COCO class IDs ──────────────────────────────────────────────────────────
PERSON_ID     = 0
MOTORCYCLE_ID = 3
BICYCLE_ID    = 1
CAR_ID        = 2
BUS_ID        = 5
TRUCK_ID      = 7

COLORS = {
    "No Helmet":            (0,   0,   255),
    "3-Seater Violation":   (0,   140, 255),
    "No Helmet + 3-Seater": (180, 0,   220),
    "motorcycle":           (200, 200, 200),
    "person":               (0,   200, 0  ),
    "helmet":               (0,   255, 0  ),
    "no_helmet":            (0,   0,   255),
}


# ─── Drawing helpers ─────────────────────────────────────────────────────────

def draw_box(img, x1, y1, x2, y2, label, color, thickness=2, font_scale=0.6):
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)
    cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
    cv2.putText(img, label, (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_no_helmet_warning(img: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    """
    Draw a bold NO HELMET warning on a person bounding box.
    - Thick red border (4px)
    - Red filled bar at top with white 'NO HELMET' text
    - Red X circle on head area
    """
    # Thick red border
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 4)

    # Filled red bar above box
    bar_h  = 34
    bar_y1 = max(0, y1 - bar_h)
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, bar_y1), (x2, y1), (0, 0, 200), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    # White text in bar
    label  = "NO HELMET"
    font   = cv2.FONT_HERSHEY_DUPLEX
    fscale = 0.62
    fthick = 2
    (tw, th), _ = cv2.getTextSize(label, font, fscale, fthick)
    text_x = x1 + max(0, ((x2 - x1) - tw) // 2)
    text_y = bar_y1 + bar_h // 2 + th // 2
    cv2.putText(img, label, (text_x, text_y), font, fscale,
                (255, 255, 255), fthick, cv2.LINE_AA)

    # Red X circle on head
    head_cy = y1 + int((y2 - y1) * 0.09)
    head_cx = (x1 + x2) // 2
    radius  = max(14, (x2 - x1) // 4)
    cv2.circle(img, (head_cx, head_cy), radius, (0, 0, 255), 3)
    cv2.line(img,
             (head_cx - radius + 5, head_cy - radius + 5),
             (head_cx + radius - 5, head_cy + radius - 5),
             (0, 0, 255), 2)
    cv2.line(img,
             (head_cx + radius - 5, head_cy - radius + 5),
             (head_cx - radius + 5, head_cy + radius - 5),
             (0, 0, 255), 2)


def draw_banner(img, text, color):
    overlay = img.copy()
    h, w = img.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, 54), color, -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, img)
    cv2.putText(img, text, (12, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)


# ─── Helmet detection heuristic ──────────────────────────────────────────────

def _check_helmet_skin(frame: np.ndarray, head_box: List[int]) -> bool:
    """
    Check if head area has helmet using skin color analysis.
    Returns True  = helmet present (head covered, low skin).
    Returns False = NO helmet (skin exposed on head).
    """
    x1, y1, x2, y2 = head_box
    fh, fw = frame.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(fw, x2); y2 = min(fh, y2)

    if x2 <= x1 or y2 <= y1:
        return False   # can't read → assume no helmet

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Skin range covering Indian skin tones (light to dark)
    lower_skin = np.array([0,  15,  60], dtype=np.uint8)
    upper_skin = np.array([25, 255, 255], dtype=np.uint8)
    skin_mask  = cv2.inRange(hsv, lower_skin, upper_skin)

    total  = crop.shape[0] * crop.shape[1]
    skin_p = cv2.countNonZero(skin_mask)
    if total == 0:
        return False

    skin_ratio = skin_p / total

    # >30% skin in head region → NO helmet
    return skin_ratio < 0.30


def _check_helmet_brightness(frame: np.ndarray, head_box: List[int]) -> bool:
    """
    Secondary check: helmets are usually smooth, uniform colored objects.
    High variance in head region = likely hair/skin = no helmet.
    Returns True = helmet likely. False = no helmet likely.
    """
    x1, y1, x2, y2 = head_box
    fh, fw = frame.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(fw, x2); y2 = min(fh, y2)

    if x2 <= x1 or y2 <= y1:
        return False

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    gray     = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    variance = float(np.var(gray))

    # Low variance = uniform = likely helmet
    # High variance = complex texture = likely hair/face = no helmet
    return variance < 800


# ─── Main Detector ───────────────────────────────────────────────────────────

class ViolationDetector:
    """
    YOLOv10-powered traffic violation detector.

    Usage:
        detector = ViolationDetector(model_path="yolov10n.pt", confidence=0.30)
        annotated_frame, detections = detector.process_frame(frame)
    """

    def __init__(
        self,
        model_path: str = "yolov10n.pt",
        confidence: float = 0.30,
        iou: float = 0.45,
        detect_no_helmet: bool = True,
        detect_3seater: bool = True,
        device: Optional[str] = None,
    ):
        self.confidence       = confidence
        self.iou              = iou
        self.detect_no_helmet = detect_no_helmet
        self.detect_3seater   = detect_3seater
        self.model_path       = model_path

        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            if device:
                self.model.to(device)
            self._model_loaded = True
            logger.info(f"YOLOv10 model loaded: {model_path}")
        except ImportError:
            logger.warning("ultralytics not installed — DEMO mode")
            self.model = None
            self._model_loaded = False
        except Exception as e:
            logger.error(f"Model load error: {e} — DEMO mode")
            self.model = None
            self._model_loaded = False

        self._has_helmet_class = False
        if self._model_loaded and self.model:
            names = self.model.names or {}
            helmet_names = {v.lower() for v in names.values()}
            if "helmet" in helmet_names or "no_helmet" in helmet_names:
                self._has_helmet_class = True
                logger.info("Custom helmet-aware model detected!")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _iou(self, b1, b2):
        x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
        inter = max(0, x2-x1) * max(0, y2-y1)
        if inter == 0: return 0.0
        a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
        a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    def _box_center(self, box):
        return ((box[0]+box[2])/2, (box[1]+box[3])/2)

    def _is_inside(self, inner, outer, margin=40):
        cx, cy = self._box_center(inner)
        return (outer[0]-margin <= cx <= outer[2]+margin and
                outer[1]-margin <= cy <= outer[3]+margin)

    def _estimate_plate_roi(self, vbox):
        x1, y1, x2, y2 = vbox
        h = y2-y1; w = x2-x1
        return [
            max(0, (x1+x2)//2 - int(w*0.35)),
            max(0, int(y2 - h*0.22)),
            (x1+x2)//2 + int(w*0.35),
            int(y2 + h*0.05),
        ]

    def _get_head_box(self, person_box: List[int], frame_shape: Tuple) -> List[int]:
        """
        Extract head region from person bounding box.
        ✅ KEY FIX: Uses top 18% of person height as head.
        Widens the box since riders lean forward.
        """
        px1, py1, px2, py2 = person_box
        ph = py2 - py1
        pw = px2 - px1
        fh, fw = frame_shape[:2]

        head_y1 = py1
        head_y2 = min(fh, py1 + int(ph * 0.18))   # top 18% only
        # Wider than person width to catch helmet on sides
        head_x1 = max(0,  px1 - int(pw * 0.05))
        head_x2 = min(fw, px2 + int(pw * 0.05))

        return [head_x1, head_y1, head_x2, head_y2]

    def _person_has_helmet(self, frame: np.ndarray, person_box: List[int],
                           helmets: List[Dict]) -> bool:
        """
        ✅ IMPROVED: 3-method helmet check.

        Method 1: Custom model explicit helmet/no_helmet class detection.
        Method 2: Skin color ratio in head region.
        Method 3: Brightness variance (helmet = smooth, uniform).

        Returns True if helmet present, False if NO helmet.
        """
        head_box = self._get_head_box(person_box, frame.shape)

        # Method 1: Any helmet class detection overlaps head?
        if helmets:
            helmet_overlap = any(
                self._iou(h["bbox"], head_box) > 0.10
                for h in helmets
            )
            if helmet_overlap:
                return True   # helmet confirmed

        # Method 2: Skin color analysis
        skin_check = _check_helmet_skin(frame, head_box)

        # Method 3: Brightness variance
        brightness_check = _check_helmet_brightness(frame, head_box)

        # ✅ Both checks must agree there's a helmet → otherwise flag as NO helmet
        # This makes detection more sensitive (catches more violations)
        has_helmet = skin_check and brightness_check
        return has_helmet

    # ── Demo mode ─────────────────────────────────────────────────────────────

    def _demo_process(self, frame):
        img = frame.copy()
        h, w = img.shape[:2]
        draw_banner(img, "DEMO MODE — Install ultralytics for real detection", (0, 100, 180))
        vx1, vy1, vx2, vy2 = w//4, h//3, 3*w//4, 4*h//5
        draw_box(img, vx1, vy1, vx2, vy2, "motorcycle [DEMO]", COLORS["motorcycle"])
        for px, py in [(w//2-60, h//3), (w//2, h//3-20)]:
            draw_no_helmet_warning(img, px, py, px+80, py+150)
        draw_box(img, vx1, vy1, vx2, vy2,
                 "NO HELMET + 3-SEATER [DEMO]",
                 COLORS["No Helmet + 3-Seater"], thickness=3)
        cv2.putText(img, "DEMO", (10, h-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,100,100), 1)
        return img, []

    # ── Main ──────────────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Run inference and detect violations.
        Returns (annotated_frame, list_of_violation_dicts).
        """
        if not self._model_loaded or self.model is None:
            return self._demo_process(frame)

        img = frame.copy()
        h, w = img.shape[:2]
        violations = []

        try:
            results = self.model.predict(
                source=img,
                conf=self.confidence,
                iou=self.iou,
                verbose=False,
            )[0]
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return img, []

        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return img, []

        all_boxes = boxes.xyxy.cpu().numpy().astype(int).tolist()
        all_cls   = boxes.cls.cpu().numpy().astype(int).tolist()
        all_conf  = boxes.conf.cpu().numpy().tolist()
        names     = self.model.names

        motorcycles = []
        persons     = []
        helmets     = []
        no_helmets  = []

        for bbox, cls_id, conf in zip(all_boxes, all_cls, all_conf):
            cls_name = names.get(cls_id, "").lower()

            if cls_id == MOTORCYCLE_ID or "motorcycle" in cls_name or "bike" in cls_name:
                motorcycles.append({"bbox": bbox, "conf": conf})
                draw_box(img, *bbox, f"motorcycle {conf:.0%}",
                         COLORS["motorcycle"], thickness=1)

            elif cls_id == PERSON_ID or "person" in cls_name:
                persons.append({"bbox": bbox, "conf": conf})
                draw_box(img, *bbox, f"person {conf:.0%}",
                         COLORS["person"], thickness=1)

            elif "no_helmet" in cls_name or "nohelmet" in cls_name:
                no_helmets.append({"bbox": bbox, "conf": conf})

            elif "helmet" in cls_name:
                helmets.append({"bbox": bbox, "conf": conf})

        # ── Violation check per motorcycle ────────────────────────────────────
        for moto in motorcycles:
            mb        = moto["bbox"]
            plate_roi = self._estimate_plate_roi(mb)

            persons_on_moto = [
                p for p in persons
                if self._is_inside(p["bbox"], mb, margin=60)
            ]
            person_count = len(persons_on_moto)

            # ── 3-Seater check ────────────────────────────────────────────────
            is_3seater = self.detect_3seater and person_count >= 3

            # ── No-Helmet check ───────────────────────────────────────────────
            is_no_helmet      = False
            helmet_conf       = 0.0
            no_helmet_persons = []

            if self.detect_no_helmet and person_count > 0:

                if self._has_helmet_class:
                    # Custom trained model
                    for nh in no_helmets:
                        if self._is_inside(nh["bbox"], mb, margin=60):
                            is_no_helmet = True
                            helmet_conf  = max(helmet_conf, nh["conf"])
                            no_helmet_persons.append(nh["bbox"])

                else:
                    # ✅ COCO model heuristic — check each rider
                    for p in persons_on_moto:
                        has_helmet = self._person_has_helmet(
                            frame, p["bbox"], helmets
                        )
                        if not has_helmet:
                            is_no_helmet = True
                            helmet_conf  = max(helmet_conf, p["conf"] * 0.82)
                            no_helmet_persons.append(p["bbox"])

            # ── Draw NO HELMET on each violating rider ────────────────────────
            for pb in no_helmet_persons:
                draw_no_helmet_warning(img, pb[0], pb[1], pb[2], pb[3])

            # ── Build & draw violation ────────────────────────────────────────
            if is_no_helmet or is_3seater:
                if is_no_helmet and is_3seater:
                    vtype  = "No Helmet + 3-Seater"
                    color  = COLORS["No Helmet + 3-Seater"]
                    conf_v = max(moto["conf"], helmet_conf)
                elif is_no_helmet:
                    vtype  = "No Helmet"
                    color  = COLORS["No Helmet"]
                    conf_v = helmet_conf or moto["conf"]
                else:
                    vtype  = "3-Seater Violation"
                    color  = COLORS["3-Seater Violation"]
                    conf_v = moto["conf"]

                # Thick box on motorcycle
                x1, y1, x2, y2 = mb
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 4)

                # Label below motorcycle
                vio_label = f"  {vtype} | {person_count}P | {conf_v:.0%}  "
                (tw, th), _ = cv2.getTextSize(
                    vio_label, cv2.FONT_HERSHEY_DUPLEX, 0.65, 2)
                cv2.rectangle(img, (x1, y2), (x1+tw+10, y2+th+14), color, -1)
                cv2.putText(img, vio_label, (x1+5, y2+th+5),
                            cv2.FONT_HERSHEY_DUPLEX, 0.65,
                            (255, 255, 255), 2, cv2.LINE_AA)

                # Yellow plate ROI
                if plate_roi:
                    prx1, pry1, prx2, pry2 = plate_roi
                    cv2.rectangle(img, (prx1, pry1), (prx2, pry2),
                                  (0, 230, 255), 2)
                    cv2.putText(img, "PLATE ROI", (prx1, pry1-4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (0, 230, 255), 1)

                # Red alert banner at top of frame
                banner_y = 60 + len(violations) * 44
                if banner_y < h - 50:
                    ov = img.copy()
                    cv2.rectangle(ov, (0, banner_y-32), (w, banner_y+10),
                                  color, -1)
                    cv2.addWeighted(ov, 0.50, img, 0.50, 0, img)
                    cv2.putText(
                        img,
                        f"  NO HELMET DETECTED  |  {person_count} PERSON(S)"
                        f"  |  CONF: {conf_v:.0%}",
                        (10, banner_y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65,
                        (255, 255, 255), 2, cv2.LINE_AA,
                    )

                violations.append({
                    "violation":     vtype,
                    "confidence":    conf_v,
                    "bbox":          tuple(mb),
                    "plate_roi":     plate_roi,
                    "persons_count": person_count,
                })

        cv2.putText(
            img,
            f"TG-AI | {len(motorcycles)} vehicles | {len(violations)} violations",
            (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1,
        )

        return img, violations