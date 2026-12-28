from typing import Callable, NamedTuple

import cv2
import numpy as np

from detector import Box, draw_box

confidenceThreshold = 0.5


class Keypoint(NamedTuple):
    x: float
    y: float
    confidence: float


class BodyPosition(NamedTuple):
    nose: Keypoint
    left_eye: Keypoint
    right_eye: Keypoint
    left_ear: Keypoint
    right_ear: Keypoint
    left_shoulder: Keypoint
    right_shoulder: Keypoint
    left_elbow: Keypoint
    right_elbow: Keypoint
    left_wrist: Keypoint
    right_wrist: Keypoint
    left_hip: Keypoint
    right_hip: Keypoint
    left_knee: Keypoint
    right_knee: Keypoint
    left_ankle: Keypoint
    right_ankle: Keypoint


class Track(NamedTuple):
    body: BodyPosition
    box: Box | None = None


Pose = Callable[[np.ndarray], BodyPosition]
Tracker = Callable[[np.ndarray], Track]


def fake_pose(image: np.ndarray) -> BodyPosition:
    return BodyPosition(
        nose=Keypoint(0.50, 0.17, 0.9),
        left_eye=Keypoint(0.52, 0.15, 0.9),
        right_eye=Keypoint(0.48, 0.15, 0.9),
        left_ear=Keypoint(0.55, 0.16, 0.9),
        right_ear=Keypoint(0.45, 0.16, 0.9),
        left_shoulder=Keypoint(0.60, 0.28, 0.9),
        right_shoulder=Keypoint(0.40, 0.28, 0.9),
        left_elbow=Keypoint(0.65, 0.40, 0.9),
        right_elbow=Keypoint(0.35, 0.40, 0.9),
        left_wrist=Keypoint(0.67, 0.52, 0.9),
        right_wrist=Keypoint(0.33, 0.52, 0.9),
        left_hip=Keypoint(0.57, 0.52, 0.9),
        right_hip=Keypoint(0.43, 0.52, 0.9),
        left_knee=Keypoint(0.57, 0.70, 0.9),
        right_knee=Keypoint(0.43, 0.70, 0.9),
        left_ankle=Keypoint(0.57, 0.86, 0.9),
        right_ankle=Keypoint(0.43, 0.86, 0.1),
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
            track = tracker(frame)
            if track.box is not None:
                draw_box(frame, track.box)
            draw_body(frame, track.body)
            cv2.imshow("Camera", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    run_loop(lambda frame: Track(fake_pose(frame)))


if __name__ == "__main__":
    main()