import numpy as np

from crop import crop_person, kp_cropped_to_uncropped
from detector import PersonDetector, pick_person
from tracker import BodyPosition, Keypoint, Tracker, fake_tracker, run_loop

NOBODY = BodyPosition(*[Keypoint(0.0, 0.0, 0.0)] * 6)


class PersonTracker:
    def __init__(self, pose: Tracker) -> None:
        self.detector = PersonDetector()
        self.pose = pose

    def __call__(self, frame: np.ndarray) -> BodyPosition:
        box = pick_person(self.detector.detect_people(frame))
        if box is None:
            return NOBODY
        crop, region = crop_person(frame, box)
        body = self.pose(crop)
        return BodyPosition(*[kp_cropped_to_uncropped(point, region) for point in body])


def main() -> None:
    run_loop(PersonTracker(pose=fake_tracker))


if __name__ == "__main__":
    main()