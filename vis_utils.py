"""
KITTI 3D detection box visualization utilities.
Independent functions for loading, drawing image/BEV, and composing single-frame viz.
Uses local kitti_utils (no external MonoDETR dependency).
"""
import os
import numpy as np
import cv2
from PIL import Image
from kitti_utils import get_objects_from_label, Calibration

# Default colors: GT green, prediction red (BGR for OpenCV)
COLOR_GT = (0, 255, 0)
COLOR_PRED = (0, 0, 255)

# BEV default range (camera rect): x left-right, z forward; x right, z forward
# Show left-right ±40m, forward 0~70m (camera at origin, forward = up in BEV)
BEV_RANGE_X = (-40.0, 40.0)
BEV_RANGE_Z = (0.0, 70.0)
BEV_H, BEV_W = 400, 700  # pixel size for BEV panel
MAX_POINTS_FOR_BEV = 80000  # subsample if exceed for faster draw


def load_frame_data(kitti_root, idx, pred_path=None, velodyne_dir=None):
    """
    Load image, calib, GT labels, optional prediction labels, and optional point cloud for one frame.

    Args:
        kitti_root: KITTI dataset root (contains training/, ImageSets/, etc.).
        idx: Frame index (int).
        pred_path: Optional path to prediction label file or directory (if dir, uses {idx:06d}.txt).
        velodyne_dir: Optional directory of velodyne .bin files (uses {idx:06d}.bin). If None, uses kitti_root/training/velodyne.

    Returns:
        dict with keys: image (H,W,3), calib (Calibration), gt_objects (list of Object3d),
        pred_objects (list of Object3d, empty if no pred), points_rect (N,3) in camera rect or None.
    """

    data_dir = os.path.join(kitti_root, "training")
    image_dir = os.path.join(data_dir, "image_2")
    calib_dir = os.path.join(data_dir, "calib")
    label_dir = os.path.join(data_dir, "label_2")

    img_path = os.path.join(image_dir, "%06d.png" % idx)
    calib_path = os.path.join(calib_dir, "%06d.txt" % idx)
    label_path = os.path.join(label_dir, "%06d.txt" % idx)

    if not os.path.isfile(img_path):
        raise FileNotFoundError("Image not found: %s" % img_path)
    if not os.path.isfile(calib_path):
        raise FileNotFoundError("Calib not found: %s" % calib_path)
    if not os.path.isfile(label_path):
        raise FileNotFoundError("Label not found: %s" % label_path)

    image = np.array(Image.open(img_path).convert("RGB"))  # (H, W, 3) RGB
    image = image[:, :, ::-1].copy()  # to BGR for OpenCV drawing
    calib = Calibration(calib_path)
    gt_objects = get_objects_from_label(label_path)

    pred_objects = []
    if pred_path:
        if os.path.isdir(pred_path):
            pred_file = os.path.join(pred_path, "%06d.txt" % idx)
        else:
            pred_file = pred_path
        if os.path.isfile(pred_file):
            pred_objects = get_objects_from_label(pred_file)

    points_rect = None
    vdir = velodyne_dir if velodyne_dir else os.path.join(data_dir, "velodyne")
    bin_path = os.path.join(vdir, "%06d.bin" % idx)
    if os.path.isfile(bin_path):
        points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)  # x,y,z,i
        pts_lidar = points[:, :3]
        if pts_lidar.shape[0] > 0:
            points_rect = calib.lidar_to_rect(pts_lidar)

    return {
        "image": image,
        "calib": calib,
        "gt_objects": gt_objects,
        "pred_objects": pred_objects,
        "points_rect": points_rect,
    }


def draw_boxes_on_image(
    image,
    gt_objects,
    pred_objects,
    calib,
    color_gt=COLOR_GT,
    color_pred=COLOR_PRED,
    line_width=2,
    filter_classes=None,
):
    """
    Draw 3D boxes on image by projecting corners to 2D.

    Args:
        image: (H, W, 3) BGR numpy array.
        gt_objects: list of Object3d (from kitti_utils).
        pred_objects: list of Object3d.
        calib: Calibration instance.
        color_gt, color_pred: BGR tuples.
        line_width: int.
        filter_classes: optional set of class names to draw (e.g. {'Car', 'Pedestrian', 'Cyclist'}).
    """
    h, w = image.shape[:2]

    def draw_one(obj, color):
        if filter_classes is not None and obj.cls_type not in filter_classes:
            return
        try:
            corners = obj.generate_corners3d()  # (8, 3) camera rect
            pts_2d, depths = calib.rect_to_img(corners)
            pts_2d = pts_2d.astype(np.int32)
            in_front = depths > 0
            in_frame = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
            if not np.any(in_front):
                return
            # 12 edges of 3D box (indices from KITTI convention: 0-3 bottom, 4-7 top)
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            for i, j in edges:
                if in_front[i] and in_front[j]:
                    pt1 = tuple(pts_2d[i])
                    pt2 = tuple(pts_2d[j])
                    cv2.line(image, pt1, pt2, color, line_width)
        except Exception:
            pass

    for obj in gt_objects:
        draw_one(obj, color_gt)
    for obj in pred_objects:
        draw_one(obj, color_pred)


def draw_bev_with_pointcloud(
    bev_shape,
    bev_range_x,
    bev_range_z,
    points_rect,
    gt_objects,
    pred_objects,
    calib,
    color_gt=COLOR_GT,
    color_pred=COLOR_PRED,
    line_width=2,
    filter_classes=None,
):
    """
    Draw BEV: point cloud (optional) + 3D boxes projected to x-z plane (camera rect).

    Args:
        bev_shape: (height, width) in pixels.
        bev_range_x: (x_min, x_max) in meters (camera rect x).
        bev_range_z: (z_min, z_max) in meters (camera rect z).
        points_rect: (N, 3) in camera rect or None.
        gt_objects, pred_objects: list of Object3d.
        calib: Calibration (used only for consistency; boxes are already in rect).
        color_gt, color_pred: BGR.
        filter_classes: optional set of class names.
    Returns:
        (H, W, 3) BGR numpy array.
    """
    bev_h, bev_w = bev_shape
    x_min, x_max = bev_range_x
    z_min, z_max = bev_range_z

    canvas = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
    canvas[:] = (40, 40, 40)

    def to_pixel(x, z):
        # x right, z forward; pixel x = (x - x_min) / (x_max - x_min) * bev_w
        # pixel y = (z_max - z) / (z_max - z_min) * bev_h (so forward is up)
        px = int((x - x_min) / (x_max - x_min) * bev_w)
        py = int((z_max - z) / (z_max - z_min) * bev_h)
        return px, py

    if points_rect is not None and points_rect.shape[0] > 0:
        x, z = points_rect[:, 0].astype(np.float64), points_rect[:, 2].astype(np.float64)
        mask = (x >= x_min) & (x <= x_max) & (z >= z_min) & (z <= z_max)
        x, z = x[mask], z[mask]
        y_in_range = points_rect[mask, 1]
        if x.size > 0:
            # Subsample if too many points for faster drawing
            n_pts = x.size
            if n_pts > MAX_POINTS_FOR_BEV:
                rng = np.random.RandomState(42)
                idx = rng.choice(n_pts, MAX_POINTS_FOR_BEV, replace=False)
                x, z = x[idx], z[idx]
                y_in_range = y_in_range[idx]
            px = ((x - x_min) / (x_max - x_min) * (bev_w - 1)).astype(np.int32)
            py = ((z_max - z) / (z_max - z_min) * (bev_h - 1)).astype(np.int32)
            px = np.clip(px, 0, bev_w - 1)
            py = np.clip(py, 0, bev_h - 1)
            # Grayscale by height (y in camera: down positive) for visibility
            y_min, y_max = float(y_in_range.min()), float(y_in_range.max())
            scale = (y_max - y_min + 1e-6)
            intensity = np.clip((y_in_range - y_min) / scale * 180 + 75, 0, 255).astype(np.uint8)
            # Vectorized draw: one assignment per pixel (duplicates get last value)
            canvas[py, px, 0] = intensity
            canvas[py, px, 1] = intensity
            canvas[py, px, 2] = intensity

    def draw_one(obj, color):
        if filter_classes is not None and obj.cls_type not in filter_classes:
            return
        try:
            corners = obj.generate_corners3d()  # (8, 3) camera rect
            xz = corners[:, [0, 2]]  # x, z
            pts = []
            for i in range(len(xz)):
                px, py = to_pixel(xz[i, 0], xz[i, 1])
                if 0 <= px < bev_w and 0 <= py < bev_h:
                    pts.append((px, py))
            if len(pts) < 2:
                return
            # bottom face 0,1,2,3 and front line 0->1 for orientation
            bottom = [0, 1, 2, 3, 0]
            for k in range(len(bottom) - 1):
                i, j = bottom[k], bottom[k + 1]
                p1 = to_pixel(corners[i, 0], corners[i, 2])
                p2 = to_pixel(corners[j, 0], corners[j, 2])
                cv2.line(canvas, p1, p2, color, line_width)
            # optional: front direction
            cx = corners[:4, 0].mean()
            cz = corners[:4, 2].mean()
            front = (corners[0, 0] + corners[1, 0]) / 2, (corners[0, 2] + corners[1, 2]) / 2
            cv2.line(canvas, to_pixel(cx, cz), to_pixel(front[0], front[1]), color, max(1, line_width - 1))
        except Exception:
            pass

    for obj in gt_objects:
        draw_one(obj, color_gt)
    for obj in pred_objects:
        draw_one(obj, color_pred)

    return canvas


def visualize_single_frame(
    kitti_root,
    idx,
    pred_path=None,
    velodyne_dir=None,
    draw_gt=True,
    draw_pred=True,
    bev_shape=(BEV_H, BEV_W),
    bev_range_x=BEV_RANGE_X,
    bev_range_z=BEV_RANGE_Z,
    image_width=None,
    filter_classes=None,
):
    """
    Produce one stacked image: top = image with 3D boxes, bottom = BEV with point cloud and 3D boxes.

    Args:
        kitti_root, idx, pred_path, velodyne_dir: passed to load_frame_data.
        draw_gt: whether to draw GT boxes.
        draw_pred: whether to draw prediction boxes.
        bev_shape, bev_range_x, bev_range_z: BEV panel parameters.
        image_width: if set, resize image to this width (keep aspect ratio) for consistent stacking.
        filter_classes: optional set of class names (e.g. {'Car', 'Pedestrian', 'Cyclist'}).

    Returns:
        (H_total, W, 3) BGR numpy array.
    """
    data = load_frame_data(
        kitti_root, idx,
        pred_path=pred_path,
        velodyne_dir=velodyne_dir,
    )
    image = data["image"]
    calib = data["calib"]
    gt_objects = data["gt_objects"] if draw_gt else []
    pred_objects = data["pred_objects"] if draw_pred else []

    if image_width is not None and image.shape[1] != image_width:
        scale = image_width / image.shape[1]
        new_w = image_width
        new_h = int(round(image.shape[0] * scale))
        image = cv2.resize(image, (new_w, new_h))

    draw_boxes_on_image(
        image, gt_objects, pred_objects, calib,
        filter_classes=filter_classes,
    )

    bev_w_target = image.shape[1]
    bev_h_target = int(bev_shape[0] * (bev_w_target / bev_shape[1]))
    bev_img = draw_bev_with_pointcloud(
        (bev_h_target, bev_w_target),
        bev_range_x, bev_range_z,
        data["points_rect"],
        gt_objects, pred_objects, calib,
        filter_classes=filter_classes,
    )

    stacked = np.vstack([image, bev_img])
    return stacked
