from __future__ import annotations

import numpy as np
import torch


def dice_binary(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def brats_region_dice(pred: np.ndarray, target: np.ndarray) -> dict:
    return {
        "WT": dice_binary(pred > 0, target > 0),
        "TC": dice_binary(np.isin(pred, [1, 3]), np.isin(target, [1, 3])),
        "ET": dice_binary(pred == 3, target == 3),
    }


def class_dice(pred: np.ndarray, target: np.ndarray, labels=(1, 2, 3)) -> dict:
    names = {1: "NCR", 2: "ED", 3: "ET"}
    return {names[l]: dice_binary(pred == l, target == l) for l in labels}
