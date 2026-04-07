"""
2D rotated box IoU (CPU implementation using OpenCV, no CUDA).
Box format: (center_x, center_y, size_x, size_y, angle_rad).
"""
import numpy as np
import cv2


def _rotated_rect_intersection_area(box1, box2):
    """Single pair: box = (cx, cy, w, h, angle_rad). Returns intersection area."""
    (cx1, cy1, w1, h1, a1) = box1
    (cx2, cy2, w2, h2, a2) = box2
    rect1 = ((float(cx1), float(cy1)), (float(w1), float(h1)), np.degrees(a1))
    rect2 = ((float(cx2), float(cy2)), (float(w2), float(h2)), np.degrees(a2))
    ret, points = cv2.rotatedRectangleIntersection(rect1, rect2)
    if ret == 0 or points is None or len(points) < 3:
        return 0.0
    pts = points.reshape(-1, 2).astype(np.float32)
    return max(0.0, cv2.contourArea(pts))


def rotate_iou_cpu_eval(boxes, query_boxes, criterion=-1):
    """
    Rotated box IoU, CPU only. No GPU/CUDA.
    boxes: (N, 5) - center_x, center_y, size_x, size_y, angle_rad
    query_boxes: (K, 5)
    criterion: -1 = iou, 0 = inter/area1, 1 = inter/area2, 2 = inter only (for 3d kernel)
    Returns: (N, K) overlap matrix.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    query_boxes = np.asarray(query_boxes, dtype=np.float64)
    N = boxes.shape[0]
    K = query_boxes.shape[0]
    iou = np.zeros((N, K), dtype=np.float64)
    if N == 0 or K == 0:
        return iou
    area1 = boxes[:, 2] * boxes[:, 3]
    area2 = query_boxes[:, 2] * query_boxes[:, 3]
    for i in range(N):
        for j in range(K):
            inter = _rotated_rect_intersection_area(boxes[i], query_boxes[j])
            a1, a2 = area1[i], area2[j]
            if criterion == -1:
                ua = a1 + a2 - inter
                iou[i, j] = inter / ua if ua > 1e-6 else 0.0
            elif criterion == 0:
                iou[i, j] = inter / a1 if a1 > 1e-6 else 0.0
            elif criterion == 1:
                iou[i, j] = inter / a2 if a2 > 1e-6 else 0.0
            else:
                iou[i, j] = inter
    return iou.astype(boxes.dtype)


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """Alias for CPU implementation (no GPU). Keeps same API as MonoDETR eval."""
    return rotate_iou_cpu_eval(boxes, query_boxes, criterion)
