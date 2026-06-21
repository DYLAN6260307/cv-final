# 服务器运行手册

## 推荐硬件

- 题目一 2DGS：单卡 12GB 显存可尝试低分辨率；24GB 以上更稳。
- 题目一 threestudio/Magic123：建议 24GB 显存；显存不足时降低分辨率、batch 或训练步数。
- 题目二 ACT：单卡 12GB 通常可跑；数据量大时主要瓶颈是存储和加载速度。

## 目录约定

```bash
export PROJECT_ROOT=$PWD
export DATA_ROOT=$PROJECT_ROOT/data
export OUTPUT_ROOT=$PROJECT_ROOT/outputs
export REPO_ROOT=$PROJECT_ROOT/third_party
```

## 外部仓库

运行：

```bash
bash scripts/setup_external_repos.sh
```

会 clone：

- 2D Gaussian Splatting: `third_party/2d-gaussian-splatting`
- threestudio: `third_party/threestudio`
- Magic123: `third_party/Magic123`
- LeRobot: `third_party/lerobot`

不同项目依赖复杂，建议保留独立环境：

- `cv-final-orchestrator`：本仓库脚本、日志整理、报告辅助。
- `2dgs`：2D Gaussian Splatting。
- `threestudio`：文本到 3D 和可能的 Magic123 运行。
- `lerobot`：ACT 训练和评估。

## 题目一执行顺序

1. 下载 Mip-NeRF 360 背景场景：`bash scripts/download_datasets.sh mipnerf360 data/task1/background counter`。
2. 拍摄并筛选物体 A 图片；如果是视频，先运行 `task1_extract_frames.sh`。
3. `task1_prepare_colmap.sh` 生成 COLMAP 稀疏重建。
4. `task1_train_2dgs.sh` 分别训练物体 A 和背景场景。
5. `task1_generate_text3d.sh` 生成物体 B。
6. `task1_generate_image3d.sh` 生成物体 C。
7. `task1_blender_fuse.py` 做第一版融合渲染。
8. 记录训练耗时、显存、最终质量截图和视频。

## 题目二执行顺序

1. 下载 CALVIN 数据：`bash scripts/download_datasets.sh calvin data/task2/calvin ABCD`。
2. `task2_convert_calvin_to_lerobot.py` 转换 B-only 与 ABC 数据。
3. `task2_train_act.sh` 训练两个 ACT 模型。
4. `task2_eval_act.sh` 在环境 D 上评估。
5. 导出 WandB/SwanLab 曲线。
6. 收集失败案例和扰动实验结果。

## 日志命名建议

```text
task1_object_a_2dgs
task1_background_garden_2dgs
task1_object_b_threestudio
task1_object_c_magic123
task2_act_b
task2_act_abc
task2_act_b_eval_d
task2_act_abc_eval_d
```
