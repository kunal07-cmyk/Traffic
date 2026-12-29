"""Optional command-line video detector for local testing.

The main hosted application is app.py (Streamlit). This script is a small
standalone YOLO video annotator and writes the result to an output file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect objects in a traffic video and save an annotated copy."
    )
    parser.add_argument("video", type=Path, help="Path to the input video.")
    parser.add_argument(
        "--model", default="yolov10n.pt",
        help="YOLO model weights path or supported model name (default: yolov10n.pt).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("traffic_annotated.mp4"),
        help="Output video path (default: traffic_annotated.mp4).",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.45,
        help="Detection confidence threshold from 0 to 1 (default: 0.45).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.video.is_file():
        print(f"Error: input video does not exist: {args.video}")
        return 1
    if not 0.0 <= args.confidence <= 1.0:
        print("Error: --confidence must be between 0 and 1.")
        return 1

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"Error: could not open video: {args.video}")
        return 1

    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            print("Error: video has invalid frame dimensions.")
            return 1

        args.output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(args.output), fourcc, fps, (width, height)
        )
        if not writer.isOpened():
            print(f"Error: could not create output video: {args.output}")
            return 1

        model = YOLO(args.model)
        frame_count = 0

        while True:
            success, frame = capture.read()
            if not success:
                break

            result = model.predict(
                source=frame,
                conf=args.confidence,
                verbose=False,
            )[0]
            writer.write(result.plot())
            frame_count += 1

        if frame_count == 0:
            print("Error: no frames were read from the input video.")
            return 1

        print(f"Processed {frame_count} frames.")
        print(f"Annotated video saved to: {args.output.resolve()}")
        return 0

    except Exception as exc:
        print(f"Processing failed: {exc}")
        return 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    raise SystemExit(main())
