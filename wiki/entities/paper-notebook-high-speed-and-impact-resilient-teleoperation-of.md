---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2409.04639"
summary: "人形遥操作长期是难题，需要软硬件协同进步才能实现无缝直观的控制。本文提出一个集成方案，由几大要素构成：① 免标定（calibration-free）的动作捕捉与重定向——仅用 7 个 IMU 即可生成全身机器人参考；② 低延迟的快速全身运动学流式工具箱，降低端到端延迟；③ 高带宽摆线执行器（cycloidal actuators），使机器人能高速且抗冲击。在人形机器人 Nadia 上验证，通过感知、控制与驱动的协同进步，展示了遥操作的前所未有的性能。"
original: ../../sources/papers/humanoid_pnb_high-speed-and-impact-resilient-teleoperation-of.md
sources:
  - ../../sources/papers/humanoid_pnb_high-speed-and-impact-resilient-teleoperation-of.md
related:
  - ../overview/paper-notebook-category-07-teleoperation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# High-Speed and Impact Resilient Teleoperation of Humanoid Robots

**High-Speed and Impact Resilient Teleoperation of Humanoid Robots** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：07_Teleoperation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

人形遥操作长期是难题，需要软硬件协同进步才能实现无缝直观的控制。本文提出一个集成方案，由几大要素构成：① 免标定（calibration-free）的动作捕捉与重定向——仅用 7 个 IMU 即可生成全身机器人参考；② 低延迟的快速全身运动学流式工具箱，降低端到端延迟；③ 高带宽摆线执行器（cycloidal actuators），使机器人能高速且抗冲击。在人形机器人 Nadia 上验证，通过感知、控制与驱动的协同进步，展示了遥操作的前所未有的性能。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| Calibration-free | 免标定，无需繁琐标定流程 |
| IMU | 惯性测量单元（本文仅用 7 个） |
| Kinematics Streaming | 运动学流式传输，低延迟下发参考 |
| Cycloidal Actuator | 摆线执行器，高带宽、抗冲击 |
| Impact Resilient | 抗冲击，承受碰撞不损坏 |
| Retargeting | 动作重定向 |

## 为什么重要

- **遥操作性能受限于"最慢的一环"**：动捕、延迟、执行器需同步优化；
- **硬件（摆线执行器）是高速/抗冲击的物理前提**，提醒算法之外的本体重要性；
- **免标定 + 少传感器**降低使用门槛，利于现场部署；
- 高速抗冲击能力为采集"动态/接触丰富"演示提供条件。

## 流程总览

```mermaid
flowchart LR
    A["操作者<br/>Vive Focus 3 头显 + 2 控制器<br/>+ 4 个 Vive Ultimate 追踪器<br/>胸 / 腰 / 双踝"] --> B["免标定动捕<br/>运动重定向"]
    B --> C["足步流式<br/>Footstep streaming"]
    B --> D["运动学重定向<br/>骨盆 · 手 · 质心"]
    subgraph KST["Kinematics Streaming Toolbox（KST，机器人侧运行）"]
        E["滤波与安全限制<br/>bounding box · 速率 / 速度限制"] --> F["状态估计与预测<br/>补偿延迟"]
        F --> G["逆运动学 IK<br/>QP 求解关节速度"]
        G --> H["后处理<br/>速度缩放 · 加速度估计<br/>低通滤波 · 初始混合"]
    end
    D --> E
    H --> W["全身控制器<br/>momentum-based QP"]
    C --> W
    W --> R["Nadia 人形机器人<br/>摆线执行器"]
    R -.->|视觉反馈| V["digital twin 3D 场景<br/>+ 立体视觉"]
    V -.-> A
```

图依据：论文 §II / Fig.2、§III–§V。

## 核心机制

1. **软硬件一体的高速抗冲击遥操作**：感知 + 控制 + 驱动协同；
2. **免标定动捕（7 IMU）**：简化穿戴/标定即得全身参考；
3. **低延迟运动学流式**：提升跟手性；
4. **高带宽摆线执行器**：使高速与抗冲击成为可能（Nadia 验证）。

方法拆解（深读笔记小节）：免标定动捕 + 重定向（仅 7 IMU）；低延迟全身运动学流式工具箱；高带宽摆线执行器（高速 + 抗冲击）；验证；🧭 整体流程（mermaid）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

人形遥操作要做到**高速、抗冲击、低延迟**，需软硬件同步突破： - **动捕标定**繁琐、传感器多； - **延迟**高导致控制不跟手； - **执行器**带宽不足，难高速/抗冲击。

论文要：一套**感知 + 控制 + 驱动**协同的集成方案。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 07_Teleoperation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/High-Speed_and_Impact_Resilient_Teleoperation_of_Humanoid_Robots/High-Speed_and_Impact_Resilient_Teleoperation_of_Humanoid_Robots.html> |
| arXiv | <https://arxiv.org/abs/2409.04639> |
| 作者 | Sylvain Bertrand、Luigi Penco、Dexton Anderson、Duncan Calvert、Jerry Pratt、Robert Griffin 等（IHMC / Boardwalk Robotics） |
| 发表 | 2024 年 9 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇工作的论点是遥操作性能由「最慢的一环」决定，因此它不押注单点算法，而是把感知（免标定动捕）、控制（低延迟运动学流式）、驱动（高带宽摆线执行器）三层同时换掉。**

- 真正起作用的是 **协同**：7 个 IMU 的免标定动捕降低穿戴与标定门槛，运动学流式压端到端延迟，摆线执行器提供高速与抗冲击的物理前提；任一层拖后腿，跟手性都会被拉回去。
- 本页最值得记住的判断是 **本体硬件不可被算法替代**：带宽不足的执行器补不出抗冲击能力，这是对「算法万能」叙事的直接反例。
- 适用边界绑定在 **Nadia 这一特定本体与执行器方案** 上：换成低带宽传动的平台，同一套动捕 + 流式链路未必能复现高速表现。
- 下游价值可能大于遥操作本身：高速抗冲击让「动态、接触丰富」的演示采集成为可能，直接服务后续学习类方法的数据侧。
- 本页为 **笔记摘要**，量化 benchmark 与实机指标以笔记页与论文 PDF 为准（见 [参考来源](#参考来源)）。

## 与其他工作对比

- 与 [paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [动作重定向](../methods/motion-retargeting-gmr.md) — 延伸阅读，对照跨本体运动映射问题。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，了解操作员与机器人之间的控制接口。

## 关联页面

- 分类父节点：[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_high-speed-and-impact-resilient-teleoperation-of.md](../../sources/papers/humanoid_pnb_high-speed-and-impact-resilient-teleoperation-of.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/High-Speed_and_Impact_Resilient_Teleoperation_of_Humanoid_Robots/High-Speed_and_Impact_Resilient_Teleoperation_of_Humanoid_Robots.html>
- 论文：<https://arxiv.org/abs/2409.04639>
- [arXiv PDF](https://arxiv.org/pdf/2409.04639)：已通读方法部分（实验与附录以略读为准）：§I–§V（Overview、Motion Retargeting、KST、Whole-Body Controller）及执行器 Fig.3–4；实验章节仅略读

## 推荐继续阅读

- [机器人论文阅读笔记：High-Speed and Impact Resilient Teleoperation of Humanoid Robots](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/High-Speed_and_Impact_Resilient_Teleoperation_of_Humanoid_Robots/High-Speed_and_Impact_Resilient_Teleoperation_of_Humanoid_Robots.html)
