---
type: entity
project_id: adaocc-embodied
arxiv: "2609.38864"
project: "https://wangjl-nb.github.io/AdaOcc_web/"
code: "https://github.com/wangjl-nb/AdaOcc"
tags:
  - paper
  - perception
  - occupancy
  - 3d
  - navigation
  - manipulation
  - shanghaitech
status: complete
updated: 2026-12-12
summary: "AdaOcc 用稀疏语义点、可调 query 和解码深度实现面向具身任务的自适应三维占据预测。"
related:
  - ./paper-notebook-humanoid-occupancy-enabling-a-generalized-multim.md
  - ./paper-occanyscene.md
  - ../queries/robot-perception-stack-selection-loop.md
sources:
  - ../../sources/papers/last500-20261212-0096-paper-adaocc.md
  - ../../sources/papers/adaocc_arxiv_2609_38864.md
  - ../../sources/sites/adaocc.md
  - ../../sources/repos/adaocc.md
original: ../../sources/papers/last500-20261212-0096-paper-adaocc.md
---

# AdaOcc：自适应具身三维占据预测

## 一句话定义

AdaOcc 把多视角 RGB 与深度或 LiDAR 几何融合为稀疏语义点，再按计算预算调整预测精度，为导航和操作提供局部三维占据表示。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB | Red, Green, Blue | 彩色图像输入 |
| LiDAR | Light Detection and Ranging | 激光点云几何输入 |
| IoU | Intersection over Union | 占据预测的交并比 |
| mIoU | mean Intersection over Union | 各语义类别 IoU 的平均值 |

## 为什么重要

表 4 同用 EfficientNet、单张 NVIDIA H20 比较查询数；它是局部占据效率的受控对照，而不是所有视觉骨干或机器人控制时延。

## 核心机制

1. **输入适配：** 几何引导双分支编码 RGB 和点集；估计深度、深度相机与 LiDAR 统一为几何点，支持不同视角。
2. **稀疏预测：** 从几何初始化点查询，预测带语义的占据点并体素化；避免对空区域一律进行密集计算。
3. **预算自适应：** 渐进 query 学习使同一模型可调整查询数量或采用中间解码层输出，权衡精度、延迟和显存。
4. **边界约束：** containment loss 鼓励预测点位于真实占据区域，降低浮点及边界不一致。

```mermaid
flowchart TD
  RGB["多视角 RGB"] --> Enc["双分支编码"]
  Geo["深度或 LiDAR 点集"] --> Enc
  Enc --> Dec["渐进点查询解码"]
  Dec --> Occ["语义点与占据体素"]
  Occ --> Task["导航与操作"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 用户
  participant D as 数据准备脚本
  participant T as dist_train.sh
  participant M as AdaOcc 模型
  participant V as dist_val.sh
  U->>D: 准备 OccScanNet 索引与标签
  U->>T: 指定配置及训练资源
  T->>M: 加载数据与预训练权重并训练
  U->>V: 指定配置与 checkpoint
  V->>M: 加载输入并预测占据
  M-->>V: 输出占据与语义供评测
```

按[官方 README](https://github.com/wangjl-nb/AdaOcc) 准备数据、权重和对应深度模式；完整步骤见[源码归档](../../sources/repos/adaocc.md)。此图描述公开评测路径，非真实机器人部署时序。

## 实验与评测

| 设置 | 论文结果与口径 |
|------|----------------|
| Occ-ScanNet full | 占据 IoU **65.29**，11 类语义 mIoU **59.67**；官方评测网格 60×60×36，体素边长 0.08 m。 |
| 预算对照 | 论文所述 EfficientNet 变体 500 queries：mIoU 57.97、IoU 65.16、64.4 ms；与 full 主结果不是同一配置。 |
| 真实系统 | 展示 Go2 导航、ARX X5 操作和移动操作；演示不等于任意场景可靠性保证。 |

## 与其他工作对比

- **对 [OccAnyScene](./paper-occanyscene.md)：** OccAnyScene 追求一个模型覆盖室内单目与室外六相机街道的跨场景语义占据；AdaOcc 侧重同一模型在传感器配置（估计深度 / 深度相机 / LiDAR）与推理预算之间自适应，并以 Go2、ARX X5 等具身平台演示。
- **对 [Humanoid Occupancy](./paper-notebook-humanoid-occupancy-enabling-a-generalized-multim.md)：** Humanoid Occupancy 是整合硬件布局、数据采集与标注流水线并融合时序信息的人形占据系统；AdaOcc 主要采用单帧或直接聚合设置，显式时序记忆仍待探索。
- 二者均与 AdaOcc 使用不同数据集与评测口径，本页数字不可直接横比。

## 结论

**AdaOcc 的价值在于让同一占据预测框架适配传感器与推理预算，同时保持可供下游规划使用的语义几何。**

- 部署时应同时衡量 query 数、解码层数、精度与端到端延迟；预测深度的额外成本不能忽略。
- 小物体、薄结构、遮挡和反光或低纹理区域仍易出错；在目标传感器及场景下单独验证。
- 论文主要使用单帧或直接聚合设置，显式时序记忆仍待探索。
- 官方公开 OccScanNet 代码和权重；项目演示的完整真机部署流程未确认公开。

## 工程实践：复核边界

公开图像/体素协议的局部占据指标不能代替实际机械运动安全。

## 局限与风险

公开图像/体素协议的局部占据指标不能代替实际机械运动安全。

## 关联页面

- [Humanoid Occupancy](./paper-notebook-humanoid-occupancy-enabling-a-generalized-multim.md) — 侧重人形多模态与时序占据系统。
- [OccAnyScene](./paper-occanyscene.md) — 跨场景占据预测对照。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 本页感知能力在机器人视觉感知栈中的位置与选型
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：AdaOcc 将多视角 RGB 与深度或激光点云融合为稀疏语义点表征，提供可按计算预算自适应调节的局部三维占据感知。
- [Robot Navigation Workflow · 机器人导航与路径执行](../methods/robot-navigation-workflow.md)：AdaOcc 输出的局部三维占据预测可直接服务于具身机器人导航中的可通行区域识别与路径规划。

## 参考来源

- [一手原文核对](../../sources/papers/last500-20261212-0096-paper-adaocc.md)：表 4 同用 EfficientNet、单张 NVIDIA H20 比较查询数；它是局部占据效率的受控对照，而不是所有视觉骨干或机器人控制时延。

- [论文归档](../../sources/papers/adaocc_arxiv_2609_38864.md)
- [项目页归档](../../sources/sites/adaocc.md)
- [官方源码归档](../../sources/repos/adaocc.md)

## 推荐继续阅读

- [AdaOcc 论文](https://arxiv.org/abs/2609.38864)及[官方项目页](https://wangjl-nb.github.io/AdaOcc_web/)。
