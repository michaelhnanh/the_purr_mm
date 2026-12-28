import numpy as np

from crop import crop_person, kp_to_uncropped_pos
from detector import PersonDetector, pick_person
from tracker import BodyPosition, Keypoint, Pose, Track, fake_pose, run_loop

NOBODY = BodyPosition(*[Keypoint(0.0, 0.0, 0.0)] * len(BodyPosition._fields))

class PersonTracker:
    def __init__(self, pose: Pose) -> None:
        self.detector = PersonDetector()
        self.pose = pose

    def __call__(self, frame: np.ndarray) -> Track:
        box = pick_person(self.detector.detect_people(frame))
        if box is None:
            return Track(NOBODY)
        crop, region = crop_person(frame, box)
        body = self.pose(crop)
        return Track(BodyPosition(*[kp_to_uncropped_pos(point, region) for point in body]), box)


def main() -> None:
    run_loop(PersonTracker(pose=fake_pose))


if __name__ == "__main__":
    main()