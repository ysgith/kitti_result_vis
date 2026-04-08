# KITTI 3D 检测框可视化

在图像视图与 BEV（含点云）视图中可视化 KITTI 3D 检测框，支持真值/预测分色显示，以及基于 KITTI 评测指标的模型 diff（输出「模型1 优于 模型2」的帧并分别可视化真值+模型1、真值+模型2）。

## 功能

- **单帧可视化**：上方为图像 + 3D 框投影，下方为 BEV（点云 + 3D 框），真值绿色、预测红色。
- **绘制内容**：通过 `--draw` 可选仅真值（gt）、仅预测（pred）或两者（both，默认）。
- **Diff 模式**：按指定指标逐帧比较两套预测，支持 `AP / Precision / Recall / F1_score`，筛选模型1 优于 模型2 的帧，对每帧按 `--draw` 生成对应图（真值+模型1/2、仅真值、或仅模型1/2）。
- **全量可视化（all）**：对划分文件（如 `val.txt`）中的**所有帧**依次生成可视化，可仅真值、仅某一模型预测、或真值+预测；缺帧（如无预测文件）自动跳过。
- **接口预留**：支持 `--class_name` 多类别（Car / Pedestrian / Cyclist）和 `--difficulty`，便于扩展。

## 环境

- Python 3.8+
- 依赖：numpy、opencv-python、Pillow、numba  
- 项目内已包含 KITTI 读标签、标定与评测所需代码（无需 MonoDETR 仓库）

### 安装

```bash
conda create -n kitti_vis python=3.10 -y
conda activate kitti_vis
cd /path/to/kitti_vis
pip install -r requirements.txt
```

## 参数说明

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `--mode` | 是 | `single` 单帧 / `diff` 模型对比 / `all` 划分内所有帧 |
| `--kitti_root` | 是 | KITTI 数据集根目录（含 `training/`、`ImageSets/`） |
| `--out_dir` | diff / all 必填 | 输出目录（图片与 diff 时的 `diff_frames.txt`） |
| `--velodyne_dir` | 否 | 点云目录，默认 `{kitti_root}/training/velodyne` |
| `--idx` | single 必填 | 帧索引（如 0、1、3769） |
| `--pred_dir` | 否 | 预测标签目录（single / all 模式）；all 且 `--draw pred/both` 时必填 |
| `--pred_dir1` / `--pred_dir2` | diff 必填 | 两个模型的预测标签目录 |
| `--split` | 否 | 划分文件名，默认 `val`（即 `ImageSets/val.txt`） |
| `--class_name` | 否 | 可视化和 diff 指标使用的一个或多个类别（空格分隔）：Car / Pedestrian / Cyclist，默认 Car（各模式均生效） |
| `--difficulty` | 否 | 0=Easy, 1=Moderate, 2=Hard，默认 1（可传多个值） |
| `--compare_metric` | 否 | diff 比较指标：`ap / precision / recall / f1_score`，默认 `f1_score` |
| `--score_thresh` | 否 | diff 在 `precision/recall/f1_score` 下的 score 阈值，默认 `0.2` |
| `--draw` | 否 | 绘制内容：`both` 真值+预测，`gt` 仅真值，`pred` 仅预测；默认 both。single/all 仅预测时需提供 `--pred_dir` |

## 可直接运行的命令示例

以下路径为示例，请按本机实际路径修改。

**单帧可视化**（只画真值，显式指定 `--draw gt`）：

```bash
conda activate kitti_vis
cd /home/ys/project/kitti_vis

python visualize.py \
  --mode single \
  --kitti_root /media/data/dataset/KITTIDataset \
  --idx 0 \
  --draw gt
```

**单帧可视化**（只画预测，需提供 `--pred_dir`）：

```bash
python visualize.py \
  --mode single \
  --kitti_root /media/data/dataset/KITTIDataset \
  --idx 0 \
  --pred_dir /home/ys/project/Mono3D/MonoDETR/outputs/hybrid_encoder_depth_mid_add_mixup3d_conv_norm_map_geo_un_1/outputs/data \
  --draw pred \
  --out_dir ./out_single
```

**单帧可视化**（真值 + 模型1 预测，并保存到当前目录）：

```bash
python visualize.py \
  --mode single \
  --kitti_root /media/data/dataset/KITTIDataset \
  --idx 135 \
  --pred_dir /home/ys/project/Mono3D/MonoDETR/outputs_bk/monodetr_base2/outputs/data 
  --class_name Car Pedestrian \
  --out_dir ./out_single
```

**全量可视化**（对 val 划分中所有帧只画真值，输出到 `out_all_gt`）：

```bash
python visualize.py \
  --mode all \
  --kitti_root /media/data/dataset/KITTIDataset \
  --split val \
  --draw gt \
  --out_dir ./out_all_gt
```

**全量可视化**（对 val 划分中所有帧只画某一模型预测，无预测文件的帧会跳过）：

```bash
python visualize.py \
  --mode all \
  --kitti_root /media/data/dataset/KITTIDataset \
  --split val \
  --pred_dir /path/to/model_predictions \
  --draw pred \
  --out_dir ./out_all_pred
```

**Diff 模式**（默认按 `F1_score@0.2` 找出模型1 优于 模型2 的帧，并为每帧生成真值+模型1、真值+模型2 两张图）：

```bash
python visualize.py \
  --mode diff \
  --kitti_root /media/data/dataset/KITTIDataset \
  --pred_dir2 /home/ys/project/Mono3D/MonoDETR/outputs/hybrid_encoder_depth_mid_add_mixup3d_conv_norm_map_geo_un_1/outputs/data \
  --pred_dir1 /home/ys/project/Mono3D/MonoDETR/outputs_bk/monodetr_base2/outputs/data \
  --out_dir ./out_diff_base2our2 \
  --split val \
  --difficulty 0 1 2 \
  --compare_metric f1_score \
  --score_thresh 0.2
  --class_name Car Pedestrian Cyclist
```

如需保持旧行为（按 AP 比较），可显式指定：

```bash
python visualize.py \
  --mode diff \
  --kitti_root /media/data/dataset/KITTIDataset \
  --pred_dir1 /path/to/model1_predictions \
  --pred_dir2 /path/to/model2_predictions \
  --out_dir ./out_diff_ap \
  --compare_metric ap
```

运行后：

- `out_diff/diff_frames.txt`：模型1 优于 模型2 的帧 ID 列表。
- 根据 `--draw` 输出不同图片：
  - `both`（默认）：`{idx:06d}_gt_model1.png`、`{idx:06d}_gt_model2.png`
  - `gt`：`{idx:06d}_gt.png`（仅真值）
  - `pred`：`{idx:06d}_model1.png`、`{idx:06d}_model2.png`（仅预测）

## 项目结构

- `visualize.py`：主入口，解析参数并调用单帧 / diff 流程。
- `vis_utils.py`：`load_frame_data`、`draw_boxes_on_image`、`draw_bev_with_pointcloud`、`visualize_single_frame` 等可视化函数。
- `diff_utils.py`：`load_gt_and_predictions`、`compute_tp_for_frame`、`compute_diff_frames`、`visualize_diff_frame_for_idx` 等 diff 与逐帧指标计算。
- `kitti_utils.py`：本地 KITTI 工具（Object3d、Calibration、读 label/calib）。
- `kitti_common.py`：KITTI 标签格式读写（`get_label_anno`、`get_label_annos`）。
- `kitti_eval.py`：KITTI 风格评测（逐帧 IoU 匹配、TP 计算，CPU 实现）。
- `rotate_iou.py`：2D 旋转框 IoU（CPU，基于 OpenCV）。

上述函数均可单独导入复用。
