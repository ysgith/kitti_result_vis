"""
Diff utilities: load GT and two prediction sets, compute per-frame TP, select frames where model1 > model2.
Reserves interface for Pedestrian/Cyclist via class_name and difficulty.
Uses local kitti_common and kitti_eval (no MonoDETR dependency).
"""
import os
import numpy as np
import cv2
from kitti_common import get_label_anno
from kitti_eval import calculate_iou_partly, _prepare_data, compute_statistics_jit
from vis_utils import visualize_single_frame


def load_gt_and_predictions(kitti_root, image_ids, pred_dir1, pred_dir2):
    """
    Load GT and two prediction sets for the given image IDs.
    Only includes frames where both prediction files exist.

    Returns:
        gt_annos: list of anno dicts (kitti_common format)
        dt_annos_1: list of anno dicts for model1
        dt_annos_2: list of anno dicts for model2
        valid_ids: list of frame indices that have both preds
    """
    label_dir = os.path.join(kitti_root, "training", "label_2")
    gt_annos = []
    dt_annos_1 = []
    dt_annos_2 = []
    valid_ids = []
    for idx in image_ids:
        gt_path = os.path.join(label_dir, "%06d.txt" % idx)
        pred_path1 = os.path.join(pred_dir1, "%06d.txt" % idx)
        pred_path2 = os.path.join(pred_dir2, "%06d.txt" % idx)
        if not os.path.isfile(gt_path):
            continue
        if not os.path.isfile(pred_path1) or not os.path.isfile(pred_path2):
            continue
        gt_annos.append(get_label_anno(gt_path))
        dt_annos_1.append(get_label_anno(pred_path1))
        dt_annos_2.append(get_label_anno(pred_path2))
        valid_ids.append(idx)
    return gt_annos, dt_annos_1, dt_annos_2, valid_ids


def compute_tp_for_frame(gt_anno, dt_anno, current_class, difficulty, metric=2, min_overlap=0.7):
    """
    Compute number of TPs for a single frame (KITTI matching: 3D IoU threshold).

    Args:
        gt_anno, dt_anno: single-frame anno dicts (from get_label_anno).
        current_class: 0=Car, 1=Pedestrian, 2=Cyclist.
        difficulty: 0=Easy, 1=Moderate, 2=Hard.
        metric: 0=bbox, 1=bev, 2=3d.
        min_overlap: IoU threshold.
    Returns:
        tp: int.
    """
    gt_list = [gt_anno]
    dt_list = [dt_anno]
    overlaps, _, total_gt_num, total_dt_num = calculate_iou_partly(gt_list, dt_list, metric, num_parts=1)
    (gt_datas_list, dt_datas_list, ignored_gts, ignored_dets, dontcares, total_dc_num, _) = _prepare_data(
        gt_list, dt_list, current_class, difficulty, DIForDIS=True
    )
    overlap = overlaps[0]
    gt_datas = gt_datas_list[0]
    dt_datas = dt_datas_list[0]
    ignored_gt = ignored_gts[0]
    ignored_det = ignored_dets[0]
    dc_bboxes = dontcares[0]
    tp, fp, fn, _, _ = compute_statistics_jit(
        overlap, gt_datas, dt_datas, ignored_gt, ignored_det, dc_bboxes,
        metric, min_overlap=min_overlap, thresh=0.0, compute_fp=True, compute_aos=False
    )
    return tp


def compute_diff_frames(
    gt_annos,
    dt_annos_1,
    dt_annos_2,
    class_name="Car",
    difficulty=1,
    metric=2,
    min_overlap=None,
):
    """
    Return frame indices (in order of gt_annos) where model1 has more TPs than model2.

    Args:
        gt_annos, dt_annos_1, dt_annos_2: lists of anno dicts (same length).
        class_name: 'Car', 'Pedestrian', or 'Cyclist'.
        difficulty: 0=Easy, 1=Moderate, 2=Hard.
        metric: 0=bbox, 1=bev, 2=3d.
        min_overlap: IoU threshold; default Car 0.7, Pedestrian/Cyclist 0.5.
    Returns:
        list of indices into gt_annos (not frame IDs; caller must map to image_ids via valid_ids).
    """
    class_to_int = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}
    current_class = class_to_int.get(class_name, 0)
    if min_overlap is None:
        min_overlap = 0.7 if class_name == "Car" else 0.5
    diff_indices = []
    for i in range(len(gt_annos)):
        tp1 = compute_tp_for_frame(
            gt_annos[i], dt_annos_1[i], current_class, difficulty,
            metric=metric, min_overlap=min_overlap
        )
        tp2 = compute_tp_for_frame(
            gt_annos[i], dt_annos_2[i], current_class, difficulty,
            metric=metric, min_overlap=min_overlap
        )
        if tp1 > tp2:
            diff_indices.append(i)
    return diff_indices


def visualize_diff_frame_for_idx(
    kitti_root,
    idx,
    pred_dir1,
    pred_dir2,
    velodyne_dir=None,
    out_dir=None,
    filter_classes=None,
    draw_mode="both",
):
    """
    For one diff frame, save images according to draw_mode:
    - both: (1) GT + model1, (2) GT + model2
    - gt: (1) GT only
    - pred: (1) model1 only, (2) model2 only
    filter_classes: optional set of class names to draw (e.g. {'Car'}), default all.
    """
    if out_dir is None:
        return
    if draw_mode == "gt":
        img = visualize_single_frame(
            kitti_root=kitti_root,
            idx=idx,
            pred_path=None,
            velodyne_dir=velodyne_dir,
            draw_gt=True,
            draw_pred=False,
            filter_classes=filter_classes,
        )
        cv2.imwrite(os.path.join(out_dir, "%06d_gt.png" % idx), img)
        return
    if draw_mode == "pred":
        img1 = visualize_single_frame(
            kitti_root=kitti_root,
            idx=idx,
            pred_path=pred_dir1,
            velodyne_dir=velodyne_dir,
            draw_gt=False,
            draw_pred=True,
            filter_classes=filter_classes,
        )
        img2 = visualize_single_frame(
            kitti_root=kitti_root,
            idx=idx,
            pred_path=pred_dir2,
            velodyne_dir=velodyne_dir,
            draw_gt=False,
            draw_pred=True,
            filter_classes=filter_classes,
        )
        cv2.imwrite(os.path.join(out_dir, "%06d_model1.png" % idx), img1)
        cv2.imwrite(os.path.join(out_dir, "%06d_model2.png" % idx), img2)
        return
    # draw_mode == "both"
    img1 = visualize_single_frame(
        kitti_root=kitti_root,
        idx=idx,
        pred_path=pred_dir1,
        velodyne_dir=velodyne_dir,
        draw_gt=True,
        draw_pred=True,
        filter_classes=filter_classes,
    )
    img2 = visualize_single_frame(
        kitti_root=kitti_root,
        idx=idx,
        pred_path=pred_dir2,
        velodyne_dir=velodyne_dir,
        draw_gt=True,
        draw_pred=True,
        filter_classes=filter_classes,
    )
    cv2.imwrite(os.path.join(out_dir, "%06d_gt_model1.png" % idx), img1)
    cv2.imwrite(os.path.join(out_dir, "%06d_gt_model2.png" % idx), img2)


def compute_diff_frames_with_valid_ids(
    kitti_root,
    image_ids,
    pred_dir1,
    pred_dir2,
    class_name="Car",
    difficulty=1,
):
    """
    Convenience: load data, compute diff, return list of frame IDs (not list indices) where model1 > model2.
    """
    gt_annos, dt_annos_1, dt_annos_2, valid_ids = load_gt_and_predictions(
        kitti_root, image_ids, pred_dir1, pred_dir2
    )
    diff_indices = compute_diff_frames(
        gt_annos, dt_annos_1, dt_annos_2,
        class_name=class_name, difficulty=difficulty
    )
    return [valid_ids[i] for i in diff_indices]
