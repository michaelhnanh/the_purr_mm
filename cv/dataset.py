import json
from typing import NamedTuple
from tracker import BodyPosition

class LabeledPerson(NamedTuple):
    file_name: str
    frame_width: int
    frame_height: int
    bbox_frame_px: list[float]
    keypoints_frame_px: list[float]
    num_keypoints: int
    is_crowd: bool

annotations_path = "coco/annotations/person_keypoints_val2017.json"

def load_people(path):
    with open(path, "r", encoding="utf-8") as file:
        coco = json.load(file)

    images = coco["images"]
    annotations = coco["annotations"]

    assert tuple(coco["categories"][0]["keypoints"]) == BodyPosition._fields

    lookup_image = {image["id"]: image for image in images}

    people = []
    for annotation in annotations:
        image = lookup_image[annotation["image_id"]]
        person = LabeledPerson(
            file_name=image["file_name"],
            frame_width=image["width"],
            frame_height=image["height"],
            bbox_frame_px=annotation["bbox"],
            keypoints_frame_px=annotation["keypoints"],
            num_keypoints=annotation["num_keypoints"],
            is_crowd=bool(annotation["iscrowd"])
        )
        if meets_criteria(person):
            people.append(person)

    print(len(annotations))
    print(len(people))
    return people

def meets_criteria(person):
    left_frame_px, top_frame_px, box_width_frame_px, box_height_frame_px = person.bbox_frame_px
    return not person.is_crowd and person.num_keypoints > 3 and box_height_frame_px > 60

def get_box(person):
    