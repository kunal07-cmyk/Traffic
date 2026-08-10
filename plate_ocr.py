
"""
plate_ocr.py — License Plate OCR using Tesseract
==================================================
Extracts and reads license plate text from vehicle bounding box regions.

Pipeline:
  1. Crop ROI from frame
  2. Preprocess (grayscale, denoise, deskew, threshold)
  3. Run Tesseract OCR with vehicle plate config
  4. Post-process / validate plate text

Depends on: pytesseract, OpenCV, NumPy, Pillow
"""

import cv2
import numpy as np
import re
import os
import logging
from typing import Optional, Tuple, List
from PIL import Image

logger = logging.getLogger(__name__)

# ─── Try importing pytesseract + Auto-detect Windows path ───────────────────
try:
    import pytesseract

    # ✅ Auto-detect Tesseract on Windows
    TESSERACT_PATHS = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\kunal\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
        r"C:\tools\Tesseract-OCR\tesseract.exe",
    ]

    tesseract_found = False
    for path in TESSERACT_PATHS:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            tesseract_found = True
            logger.info(f"Tesseract found at: {path}")
            break

    if not tesseract_found:
        # Try system PATH as fallback
        try:
            pytesseract.get_tesseract_version()
            tesseract_found = True
            logger.info("Tesseract found in system PATH")
        except Exception:
            logger.warning(
                "Tesseract not found! Download from: "
                "https://github.com/UB-Mannheim/tesseract/wiki"
            )

    _TESSERACT_AVAILABLE = tesseract_found

except ImportError:
    _TESSERACT_AVAILABLE = False
    logger.warning("pytesseract not installed — run: pip install pytesseract")


# ─── Common plate patterns ──────────────────────────────────────────────────
PLATE_PATTERNS = [
    # India: MH 12 AB 1234 / KA 01 AB 1234
    r'^[A-Z]{2}\s?\d{2}\s?[A-Z]{1,2}\s?\d{4}$',
    # Indonesia: B 1234 ABC
    r'^[A-Z]{1,2}\s?\d{4}\s?[A-Z]{1,3}$',
    # Generic alphanumeric 5-12 chars
    r'^[A-Z0-9]{5,12}$',
]

NOISE_CHARS = re.compile(r'[^A-Z0-9\s\-]')


class PlateOCR:
    """
    Tesseract-based license plate OCR engine.

    Usage:
        ocr = PlateOCR()
        plate_text, plate_img = ocr.extract_plate(frame, roi=[x1,y1,x2,y2])
    """

    def __init__(self, tesseract_cmd: Optional[str] = None):
        # ✅ Allow manual override of tesseract path
        if tesseract_cmd and os.path.exists(tesseract_cmd):
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            logger.info(f"Tesseract manually set to: {tesseract_cmd}")

        self._configs = [
            "--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "--psm 13 --oem 3",
        ]

    # ── Image preprocessing ───────────────────────────────────────────────────

    def _crop_roi(
        self, frame: np.ndarray, roi: List[int], expand: int = 20
    ) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        x1 = max(0, roi[0] - expand)
        y1 = max(0, roi[1] - expand)
        x2 = min(w, roi[2] + expand)
        y2 = min(h, roi[3] + expand)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def _preprocess(self, img: np.ndarray) -> List[np.ndarray]:
        results = []

        target_h = max(60, img.shape[0] * 2)
        scale = target_h / img.shape[0]
        resized = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # 1. Simple binary threshold
        _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(thresh1)

        # 2. Adaptive threshold
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh2 = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        results.append(thresh2)

        # 3. Inverted adaptive
        results.append(cv2.bitwise_not(thresh2))

        # 4. CLAHE + threshold
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        eq = clahe.apply(gray)
        _, thresh4 = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(thresh4)

        # 5. Morphological cleanup
        kernel = np.ones((2, 2), np.uint8)
        morph = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel)
        results.append(morph)

        return results

    def _deskew(self, img: np.ndarray) -> np.ndarray:
        try:
            coords = np.column_stack(np.where(img > 0))
            if len(coords) < 10:
                return img
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = 90 + angle
            if abs(angle) > 15:
                return img
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
            return rotated
        except Exception:
            return img

    # ── Post-processing ───────────────────────────────────────────────────────

    def _clean_text(self, raw: str) -> str:
        text = raw.upper().strip()
        text = NOISE_CHARS.sub('', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _validate_plate(self, text: str) -> bool:
        if len(text.replace(' ', '')) < 4:
            return False
        for pattern in PLATE_PATTERNS:
            if re.match(pattern, text.replace(' ', '')):
                return True
        has_letter = any(c.isalpha() for c in text)
        has_digit  = any(c.isdigit() for c in text)
        return has_letter and has_digit and len(text.replace(' ', '')) >= 4

    def _score_text(self, text: str) -> int:
        s = 0
        t = text.replace(' ', '')
        if self._validate_plate(text):
            s += 10
        s += min(len(t), 10)
        s += sum(1 for c in t if c.isalnum())
        return s

    # ── Main extraction method ────────────────────────────────────────────────

    def extract_plate(
        self,
        frame: np.ndarray,
        roi: List[int],
        expand: int = 20,
        lang: str = "eng",
    ) -> Tuple[str, Optional[np.ndarray]]:

        # ✅ Clear error message if Tesseract not installed
        if not _TESSERACT_AVAILABLE:
            return "INSTALL TESSERACT", None

        crop = self._crop_roi(frame, roi, expand)
        if crop is None or crop.size == 0:
            return "UNDETECTED", None

        plate_img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        variants = self._preprocess(crop)

        candidates = []
        for v_img in variants:
            v_deskew = self._deskew(v_img)
            for cfg in self._configs:
                try:
                    raw = pytesseract.image_to_string(
                        v_deskew,
                        lang=lang,
                        config=cfg,
                        timeout=3,
                    )
                    cleaned = self._clean_text(raw)
                    if cleaned:
                        candidates.append(cleaned)

                except pytesseract.TesseractNotFoundError:
                    # ✅ Helpful error with download link
                    logger.error(
                        "Tesseract binary not found!\n"
                        "Download: https://github.com/UB-Mannheim/tesseract/wiki\n"
                        "Then install to: C:\\Program Files\\Tesseract-OCR\\"
                    )
                    return "TESSERACT_NOT_INSTALLED", plate_img_rgb

                except Exception as e:
                    logger.debug(f"OCR attempt failed: {e}")
                    continue

        if not candidates:
            return "UNDETECTED", plate_img_rgb

        best = max(candidates, key=self._score_text)

        if not best or self._score_text(best) < 3:
            return "UNDETECTED", plate_img_rgb

        return best, plate_img_rgb

    # ── Batch processing ──────────────────────────────────────────────────────

    def extract_batch(
        self,
        frame: np.ndarray,
        rois: List[List[int]],
        expand: int = 20,
        lang: str = "eng",
    ) -> List[Tuple[str, Optional[np.ndarray]]]:
        return [self.extract_plate(frame, roi, expand, lang) for roi in rois]