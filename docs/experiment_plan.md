# 实验计划与高分策略

## 总体策略

本作业同时完成两个题目。报告结构建议按“两条主线 + 统一讨论”的方式组织：

- 题目一展示完整 3D 视觉链路、AIGC 资产生成、真实场景融合与视觉结果。
- 题目二展示标准机器学习实验流程、可量化指标、泛化分析和消融实验。

这样能覆盖工程完整性、可视化质量、指标分析和现象解释。

## 题目一实验矩阵

| 实验项 | 方法 | 输入 | 输出 | 关键指标 |
|---|---|---|---|---|
| 物体 A | COLMAP + 2DGS | 多视角真实照片 | 高斯资产 | PSNR/SSIM/LPIPS、训练耗时 |
| 物体 B | threestudio SDS | 文本 prompt | Mesh/隐式场 | 几何完整性、纹理清晰度、耗时 |
| 物体 C | Magic123 | 单张去背景图片 | Mesh/隐式场 | 与输入图一致性、背面合理性、耗时 |
| 背景 | 2DGS | Mip-NeRF 360 场景 | 高斯背景 | PSNR/SSIM/LPIPS、漫游稳定性 |
| 融合 | Blender 或高斯拼接 | A/B/C + 背景 | 漫游视频 | 尺度合理性、遮挡关系、视觉一致性 |

## 题目一改进项

这些改进会在报告里突出：

1. 统一坐标系与尺度标定。
   - 使用中心化、尺度归一化、Z-up 对齐，让三个资产插入场景后更可信。
2. 双路线融合说明。
   - 主路线：Mesh 资产在 Blender 中与背景渲染结果/高斯资产结合。
   - 加分路线：将 Mesh 采样为点云，再转换成高斯近似，尝试代码级拼接。
3. Prompt 与单图预处理记录。
   - 记录 prompt、negative prompt、去背景方式、种子和训练步数，保证可复现。
4. 质量对比表。
   - 不只放最终图，还比较几何、纹理、耗时、显存和失败模式。

## 题目二实验矩阵

| 实验项 | 训练数据 | 测试环境 | 指标 |
|---|---|---|---|
| ACT-B | B | D | Success Rate / Action L1 |
| ACT-ABC | A+B+C | D | Success Rate / Action L1 |
| 视觉扰动鲁棒性 | B 与 A+B+C | D + 颜色/亮度扰动 | Success Rate / Action L1 |
| action chunking 分析 | 固定模型 | D | 不同 chunk size 或预测片段的误差 |

## 题目二改进项

这些改进也会在报告里突出：

1. 公平对比。
   - B-only 与 ABC 联训使用相同 ACT 网络架构、batch size、learning rate、optimizer、epoch 和 action chunking 设置。
2. 视觉分布偏移分析。
   - 使用环境 D 和额外视觉扰动，分析颜色、纹理、背景变化对策略的影响。
3. 收敛与泛化分开讨论。
   - 训练集 Action L1 Loss 下降不一定代表 D 环境成功率提升，报告中单独解释。
4. 失败案例可视化。
   - 选取典型失败 rollouts，展示观察图、预测动作误差和任务阶段。

## 最终报告建议结构

1. Background and Task Overview
2. Dataset and Preprocessing
3. Method
4. Experiments
5. Results
6. Discussion
7. Limitations and Future Work
8. Links and Reproducibility

