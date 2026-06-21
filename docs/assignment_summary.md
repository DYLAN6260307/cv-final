# 作业要求整理

## 全局要求

- 组队人数小于或等于 2 人；同等质量下 1 人完成有额外加分。
- 报告首页必须写明所有组员姓名、学号和分工。
- 截止时间为 2026 年 6 月 23 日 23:59，北京时间。
- 可使用 Google Colab、Kaggle、AutoDL 等云端算力平台；可降低分辨率节省显存。

## 题目一：2DGS 与 AIGC 场景融合

必须完成四部分：

1. 准备三个独立 3D 物体模型。
   - 物体 A：真实物体多视角拍摄，COLMAP 位姿，2D Gaussian Splatting 重建。
   - 物体 B：threestudio，文本 prompt 到 3D，基于 2D 扩散模型和 SDS Loss。
   - 物体 C：真实单张图片去背景后，使用 Magic123 生成完整 3D 模型。
2. 背景场景重建。
   - 从 Mip-NeRF 360 等开源 3D 数据集中选一个场景。
   - 使用 2DGS 重建，作为统一环境背景。
3. 场景融合与渲染。
   - 将 A、B、C 插入背景场景。
   - 生成多视角漫游渲染视频。
4. 质量评估与技术报告。
   - 对比多视角重建、文本生成、单图生成在几何准确度、纹理细节、计算耗时上的差异。
   - 说明如何统一 threestudio/Magic123 资产与 2DGS 背景的表达形式，并完成合并渲染。

## 题目二：LeRobot ACT 跨环境泛化

必须完成三部分：

1. 基础策略训练。
   - 使用 LeRobot 中集成的 ACT。
   - 在 CALVIN 数据集上，仅使用环境 B 训练视觉-动作策略。
2. 多环境联合训练。
   - 混合环境 A、B、C 数据。
   - 使用与基础策略相同的 ACT 架构和超参数。
   - 对比训练收敛情况，如 Action L1 Loss。
3. Zero-shot 跨环境测试。
   - 将两个模型部署到未见过的环境 D。
   - 比较 Success Rate 或动作误差。
   - 重点分析 action chunking 在 visual distribution shift 下的鲁棒性。

## 提交物

- PDF 实验报告。
- Public GitHub Repository。
- 模型权重网盘链接。

