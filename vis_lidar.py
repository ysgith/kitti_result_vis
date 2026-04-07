#!/usr/bin/env python3
"""
使用 Open3D 可视化 KITTI Velodyne 点云（.bin，每点 4 个 float32：x, y, z, intensity）。

示例：
  python vis_lidar.py --kitti_root /path/to/KITTIDataset --idx 0
  python vis_lidar.py --bin /path/to/000000.bin
  python vis_lidar.py --kitti_root /path/to/KITTIDataset --idx 0 --frame lidar
"""
import argparse
import os
import sys

import numpy as np

try:
    import open3d as o3d
except ImportError:
    print("请先安装: pip install open3d", file=sys.stderr)
    raise


def load_kitti_bin(bin_path):
    raw = np.fromfile(bin_path, dtype=np.float32)
    if raw.size % 4 != 0:
        raise ValueError("点云文件长度不是 4 的倍数，可能不是 KITTI .bin 格式")
    pts = raw.reshape(-1, 4)
    return pts[:, :3]


def build_point_cloud(xyz, voxel_size=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    # 关闭 Open3D 默认的按坐标（如 Z）伪彩色，改为单一灰度
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    return pcd


def subsample(xyz, max_points, seed=0):
    n = xyz.shape[0]
    if n <= max_points:
        return xyz
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    return xyz[idx]


def main():
    parser = argparse.ArgumentParser(description="Open3D 可视化 KITTI 点云")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--kitti_root", type=str, help="KITTI 根目录（含 training/）")
    parser.add_argument("--idx", type=int, default=None, help="帧号，与 --kitti_root 联用")
    g.add_argument("--bin", type=str, help="直接指定 .bin 路径")
    parser.add_argument(
        "--velodyne_dir",
        type=str,
        default=None,
        help="点云目录；默认 {kitti_root}/training/velodyne_reduced",
    )
    parser.add_argument(
        "--frame",
        choices=("lidar", "camera_rect"),
        default="camera_rect",
        help="lidar: 雷达坐标系；camera_rect: 经标定转到相机矫正坐标系（与项目 BEV 一致）",
    )
    parser.add_argument("--voxel_size", type=float, default=0.0, help="体素下采样边长，0 表示不下采样")
    parser.add_argument("--max_points", type=int, default=1_000_000, help="最多显示点数，超出随机抽样")
    parser.add_argument("--show_axis", action="store_true", help="显示坐标系（原点附近）")
    args = parser.parse_args()

    if args.kitti_root is not None:
        if args.idx is None:
            parser.error("使用 --kitti_root 时必须提供 --idx")
        vdir = args.velodyne_dir or os.path.join(args.kitti_root, "training", "velodyne_reduced")
        bin_path = os.path.join(vdir, "%06d.bin" % args.idx)
    else:
        bin_path = args.bin

    if not os.path.isfile(bin_path):
        raise FileNotFoundError("点云文件不存在: %s" % bin_path)

    xyz = load_kitti_bin(bin_path)

    if args.kitti_root is not None and args.frame == "camera_rect":
        from kitti_utils import Calibration

        calib_path = os.path.join(args.kitti_root, "training", "calib", "%06d.txt" % args.idx)
        if not os.path.isfile(calib_path):
            raise FileNotFoundError("标定文件不存在（camera_rect 需要）: %s" % calib_path)
        calib = Calibration(calib_path)
        xyz = calib.lidar_to_rect(xyz)

    if args.max_points > 0 and xyz.shape[0] > args.max_points:
        xyz = subsample(xyz, args.max_points)

    pcd = build_point_cloud(xyz, voxel_size=args.voxel_size if args.voxel_size > 0 else None)

    geometries = [pcd]
    if args.show_axis:
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
        geometries.append(axis)

    print("点数: %d | 文件: %s | 坐标系: %s" % (len(pcd.points), bin_path, args.frame))
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="KITTI LiDAR", width=1280, height=720, left=50, top=50)
    for g in geometries:
        vis.add_geometry(g)
    ro = vis.get_render_option()
    ro.background_color = np.array([0.0, 0.0, 0.0])
    ro.point_size = 2.0
    # 使用顶点单色，避免 Open3D 默认按坐标轴伪彩色
    if hasattr(o3d.visualization, "PointColorOption"):
        ro.point_color_option = o3d.visualization.PointColorOption.Color
    elif hasattr(o3d.visualization.RenderOption, "PointColorOption"):
        ro.point_color_option = o3d.visualization.RenderOption.PointColorOption.Color
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
