from typing import NamedTuple

import cv2
import numpy as np

from detector import Box
from tracker import Keypoint

CROP_WIDTH = 192
CROP_HEIGHT = 256
MARGIN = 1.25


class Region(NamedTuple):
    left: float
    top: float
    right: float
    bottom: float


def region_around(box: Box, frame_width: int, frame_height: int) -> Region:
    left_px = box.left * frame_width
    right_px = box.right * frame_width
    top_px = box.top * frame_height
    bottom_px = box.bottom * frame_height

    box_width_px = right_px - left_px
    box_height_px = bottom_px - top_px
    center_x_px = (left_px + right_px) / 2
    center_y_px = (top_px + bottom_px) / 2

    height_px = MARGIN * max(box_height_px, box_width_px * CROP_HEIGHT / CROP_WIDTH)
    width_px = height_px * CROP_WIDTH / CROP_HEIGHT

    return Region(
        left=(center_x_px - width_px / 2) / frame_width,
        top=(center_y_px - height_px / 2) / frame_height,
        right=(center_x_px + width_px / 2) / frame_width,
        bottom=(center_y_px + height_px / 2) / frame_height,
    )


def crop_person(frame: np.ndarray, box: Box) -> tuple[np.ndarray, Region]:
    frame_height, frame_width = frame.shape[:2]
    region = region_around(box, frame_width, frame_height)

    left_px = region.left * frame_width
    top_px = region.top * frame_height
    height_px = (region.bottom - region.top) * frame_height
    zoom = CROP_HEIGHT / height_px

    move_and_zoom = np.array([
        [zoom, 0, -left_px * zoom],
        [0, zoom, -top_px * zoom],
    ])
    crop = cv2.warpAffine(frame, move_and_zoom, (CROP_WIDTH, CROP_HEIGHT))
    return crop, region


def kp_to_uncropped_pos(point: Keypoint, region: Region) -> Keypoint:
    return Keypoint(
        x=region.left + point.x * (region.right - region.left),
        y=region.top + point.y * (region.bottom - region.top),
        confidence=point.confidence,
    )