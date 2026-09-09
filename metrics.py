"""The evaluation metrics used in the RegularFlow paper."""

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def to_binary_numpy(value, threshold=0.5):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.max() > 1:
        return (value > 127).astype(np.uint8)
    return (value > threshold).astype(np.uint8)


def _strict_boundary(mask):
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded = cv2.erode(padded, kernel)[1:-1, 1:-1]
    return mask - eroded


def boundary_iou(ground_truth, prediction, dilation_ratio=0.003):
    gt = to_binary_numpy(ground_truth)
    pred = to_binary_numpy(prediction)
    h, w = gt.shape
    dilation = max(1, int(round(dilation_ratio * np.sqrt(h * h + w * w))))
    kernel = np.ones((3, 3), dtype=np.uint8)
    gt_pad = cv2.copyMakeBorder(gt, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    pred_pad = cv2.copyMakeBorder(pred, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    gt_boundary = gt_pad - cv2.erode(gt_pad, kernel, iterations=dilation)
    pred_boundary = pred_pad - cv2.erode(pred_pad, kernel, iterations=dilation)
    gt_boundary = gt_boundary[1:-1, 1:-1]
    pred_boundary = pred_boundary[1:-1, 1:-1]
    intersection = ((gt_boundary * pred_boundary) > 0).sum()
    union = ((gt_boundary + pred_boundary) > 0).sum()
    return 1.0 if union == 0 else float(intersection / union)


def boundary_f1(ground_truth, prediction, distance_threshold=2.0):
    gt = to_binary_numpy(ground_truth)
    pred = to_binary_numpy(prediction)
    gt_boundary = _strict_boundary(gt)
    pred_boundary = _strict_boundary(pred)
    gt_count = float(gt_boundary.sum())
    pred_count = float(pred_boundary.sum())
    if gt_count == 0 and pred_count == 0:
        return 1.0
    if gt_count == 0 or pred_count == 0:
        return 0.0
    gt_dist = cv2.distanceTransform(1 - gt_boundary, cv2.DIST_L2, 5)
    pred_dist = cv2.distanceTransform(1 - pred_boundary, cv2.DIST_L2, 5)
    precision = float((gt_dist[pred_boundary > 0] <= distance_threshold).sum() / (pred_count + 1e-6))
    recall = float((pred_dist[gt_boundary > 0] <= distance_threshold).sum() / (gt_count + 1e-6))
    return 2 * precision * recall / (precision + recall + 1e-6)


def boundary_ssim(ground_truth, prediction):
    gt = to_binary_numpy(ground_truth).astype(np.float32)
    pred = to_binary_numpy(prediction).astype(np.float32)
    boundary = _strict_boundary(gt.astype(np.uint8)).astype(np.float32)
    if boundary.sum() == 0:
        return float("nan")
    win_size = min(gt.shape[0], gt.shape[1], 11)
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        return float("nan")
    _, score_map = ssim(gt, pred, win_size=win_size, data_range=1.0, full=True)
    return float((score_map * boundary).sum() / (boundary.sum() + 1e-6))


def iou(ground_truth, prediction):
    gt = to_binary_numpy(ground_truth)
    pred = to_binary_numpy(prediction)
    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    return 1.0 if union == 0 else float(intersection / (union + 1e-6))


def f1(ground_truth, prediction):
    gt = to_binary_numpy(ground_truth)
    pred = to_binary_numpy(prediction)
    true_positive = np.logical_and(gt, pred).sum()
    denominator = pred.sum() + gt.sum()
    return 1.0 if denominator == 0 else float(2 * true_positive / (denominator + 1e-6))
