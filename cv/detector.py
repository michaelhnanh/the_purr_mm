# using pytorch sddlite with input size 320x320
from typing import NamedTuple
 
import cv2
import numpy as np
import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
 
PERSON_LABEL = 1


class Box(NamedTuple):
    left: float
    top: float
    right: float
    bottom: float
    score: float

class PersonDetector:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = ssdlite320_mobilenet_v3_large(weights=weights)
        self.model.eval()

    def detect_people(self, frame: np.ndarray) -> list[Box]:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
 
        # running the model.
        with torch.no_grad():
            result = self.model([image])[0]
 
        keep = (result["labels"] == PERSON_LABEL) & (result["scores"] >= self.threshold)
        # boolean masking
        boxes = result["boxes"][keep].tolist()
        scores = result["scores"][keep].tolist()
 
        return [
            Box(x1 / width, y1 / height, x2 / width, y2 / height, score)
            for (x1, y1, x2, y2), score in zip(boxes, scores)
        ]

def pick_person(boxes: list[Box]) -> Box | None:
    def distance_from_center(box: Box) -> float:
        x = (box.left + box.right) / 2
        y = (box.top + box.bottom) / 2
        return (x - 0.5) ** 2 + (y - 0.5) ** 2
 
    return min(boxes, key=distance_from_center, default=None)

def draw_box(frame: np.ndarray, box: Box) -> None:
    height, width = frame.shape[:2]
    top_left = (int(box.left * width), int(box.top * height))
    bottom_right = (int(box.right * width), int(box.bottom * height))
    cv2.rectangle(frame, top_left, bottom_right, color=(0, 255, 0), thickness=2)

def main(device_index: int = 0) -> None:
    detector = PersonDetector()
    cap = cv2.VideoCapture(device_index)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {device_index}")
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Failed to read frame from camera")
            box = pick_person(detector.detect_people(frame))
            if box is not None:
                draw_box(frame, box)
            cv2.imshow("Detector", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()