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


def crop_person(frame, box) -> tuple[np.ndarray, Region]:
    


def crop_to_frame():
    