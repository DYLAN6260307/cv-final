# 计算机视觉期末作业

本仓库整理了课程期末作业两个题目的代码、配置和报告素材：

- 题目一：基于 2DGS 与 AIGC 的多源 3D 资产生成和真实场景融合
- 题目二：基于 LeRobot/ACT 的 CALVIN 跨环境泛化实验

## 仓库内容

```text
configs/          实验矩阵、资产路径和 ACT 超参数配置
scripts/          数据准备、训练、评估、融合渲染和结果汇总脚本
docs/             数据准备、服务器运行、实验计划和调试记录
report/           LaTeX 报告源码、图表占位目录和实验结果表格目录
environment.yml   主控环境依赖
```

## 环境准备

推荐在 Linux GPU 服务器上运行。主控环境用于调度实验、准备数据、汇总日志和调用各外部项目：

```bash
conda env create -f environment.yml
conda activate cv-final-orchestrator
```

题目一会调用 2D Gaussian Splatting、threestudio 和 Magic123，题目二会调用 LeRobot。可以用下面的脚本拉取这些外部项目，然后按各项目官方说明安装对应依赖：

```bash
bash scripts/setup_external_repos.sh
```

## 数据准备

下载入口统一放在 `scripts/download_datasets.sh`。题目一默认使用 Mip-NeRF 360 的 `counter` 场景作为背景，题目二默认使用整理好的 HuggingFace LeRobot 格式 CALVIN 数据：

```bash
bash scripts/download_datasets.sh mipnerf360 data/task1/background counter
bash scripts/download_datasets.sh calvin_lerobot data/task2/lerobot all
```

如果只想先检查 Task 2 的 B 环境数据，可以运行：

```bash
bash scripts/download_datasets.sh calvin_lerobot data/task2/lerobot B
```

更完整的数据说明见 `docs/data_setup.md`。

## 实验入口

完整实验矩阵定义在 `configs/experiments.yaml`，两个任务都通过 `scripts/experiment_runner.py` 调度。正式运行前建议先 dry-run 检查路径和命令：

```bash
bash scripts/run_task1_pipeline.sh dry-run
bash scripts/run_task2_pipeline.sh dry-run
```

运行必做实验：

```bash
bash scripts/run_task1_pipeline.sh required
bash scripts/run_task2_pipeline.sh required
```

常用控制参数可以直接透传给 `experiment_runner.py`：

```bash
# 列出实验矩阵
bash scripts/run_task1_pipeline.sh list
bash scripts/run_task2_pipeline.sh list

# 从指定实验继续
bash scripts/run_task2_pipeline.sh required --start-at task2_train_act_abc

# 重新运行指定实验
python scripts/experiment_runner.py --name task1_background_2dgs_final --force
```

调度器会记录每个实验的命令、状态、耗时、返回码、stdout/stderr 日志，以及可用时的 GPU 采样信息。默认启用 `--resume`，已成功完成的实验会自动跳过。

## 题目一：3D 资产生成与融合

主流程由 `bash scripts/run_task1_pipeline.sh required` 串联完成，包含：

1. 使用 COLMAP 为真实物体 A 估计多视角位姿；
2. 使用 2DGS 重建物体 A 和 Mip-NeRF 360 背景场景；
3. 使用 threestudio 从文本生成物体 B；
4. 使用 Magic123 从单张前景图生成物体 C；
5. 使用 Blender 融合 A/B/C 与背景，并渲染漫游视频。

关键单步脚本如下：

```bash
bash scripts/task1_prepare_colmap.sh data/task1/object_a data/task1/object_a_colmap
bash scripts/task1_train_2dgs.sh data/task1/object_a_colmap/dense outputs/task1/object_a_2dgs 30000
bash scripts/task1_train_2dgs.sh data/task1/background/counter outputs/task1/background_counter_2dgs 30000
bash scripts/task1_generate_text3d.sh "a small ceramic robot holding a camera, high quality, clean geometry" outputs/task1/object_b_text3d
bash scripts/task1_generate_image3d.sh data/task1/object_c/input.png outputs/task1/object_c_magic123
```

如果物体 A 使用 CO3D 序列，可以用 `task1_select_co3d_sequence.py` 从指定类别中抽取一段序列作为 COLMAP 输入：

```bash
python scripts/task1_select_co3d_sequence.py \
  --co3d-root data/co3d \
  --category apple \
  --index 0 \
  --output-dir data/task1/object_a/images \
  --max-frames 150 \
  --overwrite
```

融合渲染有两条脚本路径：

- `scripts/task1_blender_fuse.py`：在 Blender 中导入点云/网格，统一尺度和相机路径后输出场景与视频；
- `scripts/task1_render_gaussian_fusion.sh`：将多个资产融合成 Gaussian point cloud 后调用 2DGS renderer 渲染。

## 题目二：ACT 跨环境泛化

主流程由 `bash scripts/run_task2_pipeline.sh required` 串联完成，包含：

1. 准备 CALVIN split B 的 LeRobot 数据集；
2. 合并 split A/B/C 作为联合训练数据；
3. 准备 split D 作为未见环境评估数据；
4. 分别训练 B-only ACT 和 ABC ACT；
5. 在环境 D 上做 zero-shot 评估并比较泛化能力。

关键单步脚本如下：

```bash
python scripts/task2_prepare_hf_calvin_lerobot.py \
  --repo-id xiaoma26/calvin-lerobot \
  --output-root data/task2/lerobot \
  --dataset-name local__calvin_env_abc \
  --splits A B C \
  --overwrite

bash scripts/task2_train_act.sh local/calvin_env_abc outputs/task2/act_abc data/task2/lerobot/local__calvin_env_abc
bash scripts/task2_eval_act.sh outputs/task2/act_abc/checkpoints/last/pretrained_model data/task2/lerobot/local__calvin_env_d outputs/task2/eval_abc_on_d
```

可选实验入口：

```bash
bash scripts/run_task2_pipeline.sh improvement
bash scripts/run_task2_pipeline.sh visual-shift
bash scripts/run_task2_pipeline.sh chunk-ablation
```

其中 `task2_offline_action_l1.py` 提供离线 Action L1 评估逻辑，`standardize_task2_lerobot_schema.py` 用于修正不同 LeRobot 版本之间的数据字段差异，`task2_convert_calvin_to_lerobot.py` 保留给原始 CALVIN 数据转换场景。

## 结果汇总

实验完成后运行：

```bash
python scripts/collect_experiment_results.py --task task1 --task task2
```

脚本会根据 `configs/experiments.yaml`、实验状态文件、日志和常见 metrics 文件生成报告表格：

```text
report/tables/experiment_results.csv
report/tables/experiment_results.md
```

汇总字段包括实验名称、任务、阶段、标签、状态、耗时、返回码、输出检查结果，以及能从日志中解析到的 PSNR、SSIM、LPIPS、loss、Action L1、Success Rate 等指标。

## 报告

报告源码位于 `report/main.tex`。实验结果表格由 `collect_experiment_results.py` 生成后，可直接作为 LaTeX 报告的结果补充材料使用。更多实验设计和服务器运行记录见 `docs/experiment_plan.md`、`docs/server_runbook.md` 和 `docs/server_practical_notes.md`。
