"""Polygon and bounding-box operations shared by the video workflows."""

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np


def as_polygons(value: list[Any]) -> list[list[list[float]]]:
    """Accept either one polygon or a list of disjoint polygons."""
    if not value:
        return []
    first = value[0]
    if isinstance(first, (list, tuple)) and len(first) == 2 and all(isinstance(v, (int, float)) for v in first):
        return [value]
    return list(value)


def inside(point: tuple[float, float], polygon: list[list[float]]) -> bool:
    """Include polygon boundary points in ROI membership."""
    return cv2.pointPolygonTest(np.asarray(polygon, dtype=np.int32), point, False) >= 0


def box_iou(first: Sequence[int], second: Sequence[int]) -> float:
    """Return intersection over union for two xyxy boxes."""
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / max(1, first_area + second_area - intersection)
