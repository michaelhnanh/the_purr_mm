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


def crop_person(frame: np.ndarray, box: Box) -> tuple[np.ndarray, Region]:
    frame_height, frame_width = frame.shape[:2]

    center_x = (box.left + box.right) / 2 * frame_width
    center_y = (box.top + box.bottom) / 2 * frame_height
    box_width = (box.right - box.left) * frame_width * MARGIN
    box_height = (box.bottom - box.top) * frame_height * MARGIN

    aspect = CROP_WIDTH / CROP_HEIGHT
    height = max(box_height, box_width / aspect, 1)
    width = height * aspect

    left = round(center_x - width / 2)
    top = round(center_y - height / 2)
    right = left + max(round(width), 1)
    bottom = top + max(round(height), 1)

    inside_left, inside_right = np.clip([left, right], 0, frame_width)
    inside_top, inside_bottom = np.clip([top, bottom], 0, frame_height)

    cut = np.zeros((bottom - top, right - left, 3), dtype=frame.dtype)
    cut[
        inside_top - top : inside_bottom - top,
        inside_left - left : inside_right - left,
    ] = frame[inside_top:inside_bottom, inside_left:inside_right]

    shrinking = cut.shape[0] > CROP_HEIGHT
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    crop = cv2.resize(cut, (CROP_WIDTH, CROP_HEIGHT), interpolation=interpolation)

    region = Region(
        left / frame_width,
        top / frame_height,
        right / frame_width,
        bottom / frame_height,
    )
    return crop, region


def kp_to_uncropped_pos(point: Keypoint, region: Region) -> Keypoint:
    return Keypoint(
        x=region.left + point.x * (region.right - region.left),
        y=region.top + point.y * (region.bottom - region.top),
        confidence=point.confidence,
    )