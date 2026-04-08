"""
KITTI 3D detection box visualization: single-frame, diff, and all-frames modes.
All paths are passed via arguments (no hardcoded defaults).
"""
import os
import argparse
from vis_utils import visualize_single_frame
from diff_utils import compute_diff_frames, load_gt_and_predictions, visualize_diff_frame_for_idx


def parse_args():
    parser = argparse.ArgumentParser(description="KITTI 3D box visualization (image + BEV with point cloud)")
    parser.add_argument("--mode", type=str, choices=["single", "diff", "all"], required=True, help="single: one frame; diff: model1 vs model2; all: all frames in split (GT or one model pred)")
    parser.add_argument("--kitti_root", type=str, required=True, help="KITTI dataset root (contains training/, ImageSets/)")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for saved images")
    parser.add_argument("--velodyne_dir", type=str, default=None, help="Velodyne .bin directory; default: {kitti_root}/training/velodyne")
    # single mode
    parser.add_argument("--idx", type=int, default=None, help="Frame index (single mode)")
    parser.add_argument("--pred_dir", type=str, default=None, help="Prediction label directory or file (single / all mode)")
    # diff mode
    parser.add_argument("--pred_dir1", type=str, default=None, help="Model1 prediction directory (diff mode)")
    parser.add_argument("--pred_dir2", type=str, default=None, help="Model2 prediction directory (diff mode)")
    parser.add_argument("--split", type=str, default="val", help="Split file name under ImageSets (e.g. val.txt)")
    parser.add_argument(
        "--class_name",
        type=str,
        nargs="+",
        default=["Car"],
        choices=["Car", "Pedestrian", "Cyclist"],
        help="One or more classes for visualization and diff metric; applies to all modes (default: Car)",
    )
    parser.add_argument(
        "--difficulty",
        type=int,
        nargs="+",
        default=[1],
        choices=[0, 1, 2],
        help="One or more difficulty levels: 0=Easy, 1=Moderate, 2=Hard (for diff AP metric)",
    )
    parser.add_argument(
        "--compare_metric",
        type=str,
        default="f1_score",
        choices=["ap", "precision", "recall", "f1_score"],
        help="Diff compare metric: ap / precision / recall / f1_score (default: f1_score)",
    )
    parser.add_argument(
        "--score_thresh",
        type=float,
        default=0.2,
        help="Score threshold for precision/recall/f1_score in diff mode (default: 0.2)",
    )
    parser.add_argument("--draw", type=str, default="both", choices=["both", "gt", "pred"], help="What to draw: both=GT+pred, gt=only GT, pred=only predictions (default: both)")
    return parser.parse_args()


def main():
    args = parse_args()
    selected_classes = set(args.class_name)
    if args.mode == "single":
        if args.idx is None:
            raise ValueError("--idx required in single mode")
        if args.draw == "pred" and args.pred_dir is None:
            raise ValueError("--pred_dir required when --draw pred")
        out_path = None
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            out_path = os.path.join(args.out_dir, "%06d.png" % args.idx)
        draw_gt = args.draw in ("both", "gt")
        draw_pred = args.draw in ("both", "pred") and (args.pred_dir is not None)
        img = visualize_single_frame(
            kitti_root=args.kitti_root,
            idx=args.idx,
            pred_path=args.pred_dir,
            velodyne_dir=args.velodyne_dir,
            draw_gt=draw_gt,
            draw_pred=draw_pred,
            filter_classes=selected_classes,
        )
        if out_path:
            import cv2
            cv2.imwrite(out_path, img)
            print("Saved:", out_path)
        else:
            import cv2
            cv2.imshow("kitti_vis", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    if args.mode == "diff":
        if args.pred_dir1 is None or args.pred_dir2 is None:
            raise ValueError("--pred_dir1 and --pred_dir2 required in diff mode")
        if args.out_dir is None:
            raise ValueError("--out_dir required in diff mode")
        os.makedirs(args.out_dir, exist_ok=True)
        split_file = os.path.join(args.kitti_root, "ImageSets", args.split + ".txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError("Split file not found: %s" % split_file)
        with open(split_file) as f:
            image_ids = [int(x.strip()) for x in f.readlines()]
        gt_annos, dt_annos_1, dt_annos_2, valid_ids = load_gt_and_predictions(
            args.kitti_root, image_ids, args.pred_dir1, args.pred_dir2,
        )
        diff_indices = compute_diff_frames(
            gt_annos, dt_annos_1, dt_annos_2,
            class_name=args.class_name,
            difficulty=args.difficulty,
            compare_metric=args.compare_metric,
            score_thresh=args.score_thresh,
        )
        diff_ids = [valid_ids[i] for i in diff_indices]
        list_path = os.path.join(args.out_dir, "diff_frames.txt")
        with open(list_path, "w") as f:
            for idx in diff_ids:
                f.write("%06d\n" % idx)
        metric_label = args.compare_metric.upper() if args.compare_metric != "f1_score" else "F1_score"
        if args.compare_metric == "ap":
            metric_desc = metric_label
        else:
            metric_desc = "%s@%.3f" % (metric_label, args.score_thresh)
        print("Diff frames by %s (model1 > model2, classes=%s, difficulty=%s): %d written to %s" % (
            metric_desc,
            ",".join(args.class_name),
            ",".join([str(d) for d in args.difficulty]), len(diff_ids), list_path
        ))
        for idx in diff_ids:
            visualize_diff_frame_for_idx(
                kitti_root=args.kitti_root,
                idx=idx,
                pred_dir1=args.pred_dir1,
                pred_dir2=args.pred_dir2,
                velodyne_dir=args.velodyne_dir,
                out_dir=args.out_dir,
                filter_classes=selected_classes,
                draw_mode=args.draw,
            )
        print("Saved visualization images under %s" % args.out_dir)
        return

    if args.mode == "all":
        if args.out_dir is None:
            raise ValueError("--out_dir required in all mode")
        if args.draw in ("pred", "both") and args.pred_dir is None:
            raise ValueError("--pred_dir required in all mode when --draw pred or both")
        os.makedirs(args.out_dir, exist_ok=True)
        split_file = os.path.join(args.kitti_root, "ImageSets", args.split + ".txt")
        if not os.path.isfile(split_file):
            raise FileNotFoundError("Split file not found: %s" % split_file)
        with open(split_file) as f:
            image_ids = [int(x.strip()) for x in f.readlines()]
        draw_gt = args.draw in ("both", "gt")
        draw_pred = args.draw in ("both", "pred") and (args.pred_dir is not None)
        import cv2
        saved = 0
        for idx in image_ids:
            if draw_pred:
                pred_path = os.path.join(args.pred_dir, "%06d.txt" % idx) if os.path.isdir(args.pred_dir) else args.pred_dir
                if not os.path.isfile(pred_path):
                    continue
            try:
                img = visualize_single_frame(
                    kitti_root=args.kitti_root,
                    idx=idx,
                    pred_path=args.pred_dir if draw_pred else None,
                    velodyne_dir=args.velodyne_dir,
                    draw_gt=draw_gt,
                    draw_pred=draw_pred,
                    filter_classes=selected_classes,
                )
                out_path = os.path.join(args.out_dir, "%06d.png" % idx)
                cv2.imwrite(out_path, img)
                saved += 1
            except FileNotFoundError:
                continue
        print("Saved %d frames to %s" % (saved, args.out_dir))
        return


if __name__ == "__main__":
    main()
