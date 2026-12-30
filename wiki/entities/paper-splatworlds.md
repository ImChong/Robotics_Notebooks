---
type: entity
project_id: splatworlds
arxiv: "2612.40948"
project: https://vpx-ecnu.github.io/SplatWorlds-web/
tags: [paper, 3dgs, sim2real, world-model, data-augmentation, manipulation, ecnu]
status: complete
updated: 2026-12-29
summary: "SplatWorlds 将物理交互种子与 3DGS 静态背景解耦，通过离线多视角重组扩展视觉环境而不重复物理仿真。"
original:
  - ../../sources/papers/splatworlds-arxiv-2612-40948.md
sources:
  - ../../sources/papers/splatworlds-arxiv-2612-40948.md
  - ../../sources/sites/splatworlds.md
related:
  - ../methods/generative-data-augmentation.md
  - ../methods/domain-adaptation-for-sim2real.md
  - ./paper-robotdlss.md
  - ../../roadmap/depth-sim2real.md
---

# SplatWorlds：3DGS 视觉环境重组数据引擎

## 一句话定义

先执行一次物理有效机器人-物体交互轨迹，再将前景与不同静态 Gaussian 场景的同步多视角背景合成，重复利用同样的状态和动作标签。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 持久可渲染的三维高斯场景 |
| VLM | Vision-Language Model | 筛选可用的桌面视角 |
| RANSAC | Random Sample Consensus | 拟合桌面支撑平面 |
| ACT | Action Chunking with Transformers | ACT 操作策略 |
| VLA | Vision-Language-Action | π0.5 指令动作策略 |
| FSDP | Fully Sharded Data Parallel | 训练参数分片 |

## 为什么重要

每个新场景重新生成整段机器人视频的成本高，也可能破坏动作标签或多视角一致性。将静态外观和动态物理分开，可固定轨迹预算、单独研究环境多样性；但静态背景不能代替完整的物理场景。

| 核心信息 | 内容 |
|---|---|
| 机构 | 华东师范大学 |
| 版本 | arXiv v1，2026-12-24 |
| 环境 | 500场景/1116工作区 |
| 真机 | AgileX Cobot Magic 双臂 |
| 开放 | 论文和项目展示；代码与数据按钮尚未启用 |

## 核心原理

1. 属性库→Qwen3-VL prompt→Qwen-Image 参考图→HY-World2.0生成持久3DGS；Utonia 桌点分割与 RANSAC 平面/工作方向，然后 VLM 评分筛出工作区，工作区中心/法向/工作侧决定坐标变换。
2. Isaac Sim4.2 使用简化桌面碰撞面、物体碰撞网格及机器人 URDF，cuRobo 生成关节轨迹并执行；3DGS 前景对应关节连杆与物体状态。60Hz物理，20Hz控制和摄像（decimation=3），头+两腕RGB、14维关节本体，位置控制。
3. 成功 seed 记录状态、动作、指令、前景 F、软 alpha、相机 C；离线背景 B 从同一新3DGS场景与保存相机位姿渲染，再按 alpha F+(1-alpha)B 合成；不重跑物理。可选 Difix 单步增强，仅改 RGB。
4. 固定每任务1000条训练轨迹，以1至1000工作区研究多样性。ACT无语言、π0.5有指令、均50步 action chunk；评测策略替换规划器实际在仿真闭环、场景/工作区训练测试分开。

## 流程总览

```mermaid
flowchart TD
  P["场景属性和图像"] --> W["HY-World 持久3DGS"]
  W --> S["桌面平面与 VLM 工作区筛选"]
  R["机器人 URDF 与物体碰撞几何"] --> I["cuRobo 与 Isaac Sim"]
  S --> I
  I --> T["前景、alpha、相机、状态动作种子"]
  S --> B["采样并对齐新静态环境"]
  T --> C["同步多视角背景渲染与合成"]
  B --> C
  C --> D["可选 Difix"]
  D --> A["训练 ACT 或 π0.5"]
```

## 实验结果与基线对比

| 评测 | 作者报告 |
|---|---|
| H20 边际3DGS重组 | 3.2s/样本，Cosmos 3 6645.6s，约2076.8×；含 Difix 204.6s，32.5× |
| 计入500场景/1500 seed/3000最终样本 | 摊销1054.8s vs 6690.4s，6.3×端到端 |
| ACT 同源未见 | 1环境0.7→100环境69.3→1000环境56.3% |
| π0.5 四来源 | SW1000 82.7% vs RoboSplat最佳500 72.4%，同1000 72.0% |
| 三训练种子四来源 | SW82.5±1.6% vs RoboSplat67.4±4.4%（样本SD） |
| 真机90回合/配置 | 真50/task 72.2%；真50+合成900/task 91.1%（1:9采样）；纯合成18.9% |

成功分数≥2含重试；真机纯合成在交接瓶和叠方块均0%，物理 gap 不会随视觉重组消失。3DGS vs 同内容 Gaussian planes 82.7 vs70.9%；未见水果54.7 vs18.8%，独立光追77.7 vs70%，均作者仿真报告。Bootstrap 按场景重采样、不包含训练随机性。

## 结论

数据引擎作用是低成本视觉扩展，最有效条件仍是配合真机示范。

- 2076.8×指标是离线边际，而非整个训练和数据流程速度。
- 相同标签与跨视角保持几何的能力需与真正物理场景一致性分别验收。
- 环境数更多不是对所有策略单调有益，ACT有峰值回落。
- 真机评估应分别考察首次成功、重试和失败根因，不把合成数据当真机证据。

## 工程实践

建议固定 interaction seed、保持多视角与动作对齐，再分层评估校准、状态标签、背景重组和独立物理 gap。源码运行时序图不适用：截至2026-12-29代码和数据按钮禁用。未运行模拟器或训练。

## 局限与风险

背景只改变视觉，未建模所有杂物碰撞/可交互场景；生成3DGS可能漂浮或破碎，Difix可能改变外观。只验证三桌面任务和单种双臂，非通用物理泛化；工程成本与论文硬件配置相关。

## 关联页面

- [生成式数据扩增](../methods/generative-data-augmentation.md)
- [Sim2Real 域适配](../methods/domain-adaptation-for-sim2real.md)
- [RobotDLSS](paper-robotdlss.md)
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)

## 参考来源

- [论文与附录](../../sources/papers/splatworlds-arxiv-2612-40948.md)
- [项目原始主页](../../sources/sites/splatworlds.md)

## 推荐继续阅读

- [全文](https://arxiv.org/pdf/2612.40948v1)
