from __future__ import annotations

from pathlib import Path

import numpy as np

from motion_analysis.config import DetectorSettings
from motion_analysis.errors import InferenceFailed


def nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    nms_thr: float,
    score_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    keep = scores >= score_thr
    boxes = boxes[keep]
    scores = scores[keep]
    if scores.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    order = scores.argsort()[::-1]
    selected: list[int] = []
    while order.size > 0:
        current = int(order[0])
        selected.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        overlap = _iou(boxes[current], boxes[rest])
        order = rest[overlap <= nms_thr]
    chosen = np.asarray(selected, dtype=int)
    return boxes[chosen], scores[chosen]


def iou_xyxy(box: np.ndarray, other: np.ndarray) -> float:
    return float(_iou(box, other.reshape(1, 4))[0])


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_box = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_boxes = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - intersection
    return np.where(union > 0, intersection / union, 0.0)


def decode_yolox_person(
    outputs: np.ndarray,
    input_size: tuple[int, int],
    ratio: float,
    score_thr: float,
    nms_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a DWPose YOLOX-L tensor into person boxes and scores in the original image."""

    decoded = np.array(outputs, copy=True, dtype=np.float32)
    if decoded.ndim == 2:
        decoded = decoded[None, ...]
    grids = []
    expanded = []
    height, width = input_size
    for stride in (8, 16, 32):
        grid_h = height // stride
        grid_w = width // stride
        xv, yv = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded.append(np.full((1, grid_h * grid_w, 1), stride, dtype=np.float32))
    grids_np = np.concatenate(grids, axis=1)
    expanded_np = np.concatenate(expanded, axis=1)
    if decoded.shape[1] != grids_np.shape[1] or decoded.shape[-1] <= 5:
        raise ValueError("YOLOX output does not match the expected person-detector layout.")
    decoded[..., :2] = (decoded[..., :2] + grids_np) * expanded_np
    decoded[..., 2:4] = np.exp(decoded[..., 2:4]) * expanded_np
    predictions = decoded[0]
    boxes = predictions[:, :4]
    class_scores = predictions[:, 4:5] * predictions[:, 5:]
    person_scores = class_scores[:, 0]
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    xyxy /= ratio
    return nms_xyxy(xyxy, person_scores, nms_thr, score_thr)


class YoloXPersonDetector:
    """YOLOX-L person boxes with the scores ByteTrack needs.

    rtmlib's human mode drops scores, so detection uses its preprocess and session
    and decodes the tensor here.
    """

    def __init__(self, settings: DetectorSettings, device: str) -> None:
        if settings.adapter != "yolox":
            raise ValueError(
                f"Detector adapter {settings.adapter!r} is not registered. Use 'yolox'."
            )
        if not Path(settings.path).is_file():
            raise InferenceFailed(
                f"Detector weights were not found at {settings.path}. "
                "Run scripts/download_models.py."
            )
        from rtmlib import YOLOX

        self._input_size = (int(settings.input_size[0]), int(settings.input_size[1]))
        self._score_thr = settings.score_threshold
        self._nms_thr = settings.nms_threshold
        self._model = YOLOX(
            settings.path,
            model_input_size=self._input_size,
            nms_thr=settings.nms_threshold,
            score_thr=settings.score_threshold,
            backend="onnxruntime",
            device=device,
        )

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        padded, ratio = self._model.preprocess(image)
        outputs = self._model.inference(padded)[0]
        return decode_yolox_person(
            outputs,
            self._input_size,
            float(ratio),
            self._score_thr,
            self._nms_thr,
        )
