from typing import Callable, NamedTuple

import cv2
import numpy as np

confidenceThreshold = 0.5

class Keypoint(NamedTuple):
    x: float
    y: float
    confidence: float


class BodyPosition(NamedTuple):
    left_shoulder: Keypoint
    right_shoulder: Keypoint
    left_hip: Keypoint
    right_hip: Keypoint
    left_ankle: Keypoint
    right_ankle: Keypoint

Tracker = Callable[[np.ndarray], BodyPosition]


def fake_tracker(frame: np.ndarray) -> BodyPosition:
    return BodyPosition(
        left_shoulder=Keypoint(0.60, 0.30, 0.9),
        right_shoulder=Keypoint(0.40, 0.30, 0.9),
        left_hip=Keypoint(0.57, 0.55, 0.9),
        right_hip=Keypoint(0.43, 0.55, 0.9),
        left_ankle=Keypoint(0.56, 0.90, 0.9),
        right_ankle=Keypoint(0.44, 0.90, 0.1),
    )


def draw_body(frame: np.ndarray, body: BodyPosition, threshold: float = confidenceThreshold) -> None:
    height, width = frame.shape[:2]
    for point in body:
        if point.confidence < threshold:
            continue
        center = (int(point.x * width), int(point.y * height))
        cv2.circle(frame, center, radius=5, color=(0, 0, 255), thickness=-1)


def get_frame(cap: cv2.VideoCapture) -> np.ndarray:
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read frame from camera")
    return frame


def run_loop(tracker: Tracker, device_index: int = 0) -> None:
    cap = cv2.VideoCapture(device_index)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {device_index}")
        while True:
            frame = get_frame(cap)
            body = tracker(frame)
            draw_body(frame, body)
            cv2.imshow("Camera", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    run_loop(fake_tracker)


if __name__ == "__main__":
    main()