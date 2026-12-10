---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2505.19530"
summary: "人形可在体力要求高的环境里支援人类，做需要全身协调的任务（抬运重物）。本文称之为动态移动操作（Dynamic Mobile Manipulation, DMM）——需要在动态交互力下同时控制行走、操作与姿态。论文提出在可调高度的轮式人形上做 DMM 的遥操作框架：一个人机接口（HMI）通过捕捉人体动作并施加力触觉反馈，把人体动作全身重定向到机器人。操作者用身体姿态调节机器人姿态与移动、用手臂引导操作；实时力反馈传递末端力旋量与平衡线索，闭合\"人感知 ↔ 机器人环境交互\"的回路。论文还比较了提供不同平衡辅助程度的遥行走映射，让操作者手动或自动调节机器人对负载扰动的倾斜。最终在抬举至多 2.5 kg（机器人质量 21%）的杠铃/箱子实验中验证了协调全身控制、变高度与抗扰。"
original: ../../sources/papers/humanoid_pnb_heavy-lifting-tasks-via-haptic-teleoperation-of.md
sources:
  - ../../sources/papers/humanoid_pnb_heavy-lifting-tasks-via-haptic-teleoperation-of.md
related:
  - ../overview/paper-notebook-category-07-teleoperation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Heavy lifting tasks via haptic teleoperation of a wheeled humanoid

**Heavy lifting tasks via haptic teleoperation of a wheeled humanoid** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：07_Teleoperation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

人形可在体力要求高的环境里支援人类，做需要全身协调的任务（抬运重物）。本文称之为动态移动操作（Dynamic Mobile Manipulation, DMM）——需要在动态交互力下同时控制行走、操作与姿态。论文提出在可调高度的轮式人形上做 DMM 的遥操作框架：一个人机接口（HMI）通过捕捉人体动作并施加力触觉反馈，把人体动作全身重定向到机器人。操作者用身体姿态调节机器人姿态与移动、用手臂引导操作；实时力反馈传递末端力旋量与平衡线索，闭合"人感知 ↔ 机器人环境交互"的回路。论文还比较了提供不同平衡辅助程度的遥行走映射，让操作者手动或自动调节机器人对负载扰动的倾斜。最终在抬举至多 2.5 kg（机器人质量 21%）的杠铃/箱子实验中验证了协调全身控制、变高度与抗扰。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| DMM | Dynamic Mobile Manipulation，动态移动操作 |
| HMI | Human-Machine Interface，人机接口 |
| Haptic Feedback | 力触觉反馈 |
| Wrench | 力旋量（力 + 力矩） |
| Telelocomotion | 遥行走，远程控制机器人行走 |
| Balance Assistance | 平衡辅助，帮助操作者维持机器人平衡 |

## 为什么重要

- **力触觉反馈是重载遥操作的关键**：让操作者"感受到"负载与平衡才能稳；
- **平衡辅助可调**兼顾操作者掌控与系统稳定；
- **轮式人形**在重载移动操作上是务实平台（与同组的物体参数估计工作互补）；
- DMM 的"同时控行走+操作+姿态"是全身控制的硬命题。

## 流程总览

```mermaid
flowchart LR
    HUMAN["操作员 + HMI：人体高度 h_H、俯仰 θ_H"]
    HEIGHT["高度重映射：Δh_R / h_R = β_z · Δh_H / h_H"]
    PITCH["期望俯仰估计：由已知物体质量、臂关节角解静力平衡得 θ*_R 及其速度"]
    DCM["误差动力学重映射：人机归一化 DCM 速度误差一致"]
    CTRL["机器人控制器：增益调度 LQR + 反馈线性化"]
    ROBOT["轮式人形机器人"]
    HAPTIC["触觉反馈 F_fb 回传 HMI"]
    HUMAN --> HEIGHT --> CTRL
    HUMAN --> DCM
    PITCH -->|"新俯仰设定点"| DCM
    PITCH -->|"θ*、θ̇*"| CTRL
    DCM -->|"前馈"| CTRL
    CTRL --> ROBOT
    ROBOT -->|"机器人状态"| DCM
    DCM --> HAPTIC --> HUMAN
```

图依据：论文 §III-A / B / C（式 3–13）、Fig.3(A)。

## 核心机制

1. **DMM 遥操作框架**：力触觉 HMI 把人体动作全身重定向到轮式人形；
2. **分工映射**：身体管姿态/移动、手臂管操作；
3. **实时力旋量 + 平衡反馈**：闭合感知-交互回路；
4. **可调平衡辅助**：手动/自动抗负载扰动，2.5 kg（21% 自重）重物验证。

方法拆解（深读笔记小节）：HMI 全身重定向 + 力反馈；身体管姿态/移动、手臂管操作；实时力反馈闭环；可调平衡辅助 + 评测；🧭 整体流程（mermaid）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

搬重物的**动态移动操作**要**同时**控制行走、操作、姿态，且面对**负载扰动**： - 纯自主难、纯手动遥操作又难维持平衡； - 操作者需要**感知**末端力与平衡状态才能稳。

论文要：一套**带力触觉反馈、可调平衡辅助**的轮式人形遥操作框架。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 07_Teleoperation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/Heavy_Lifting_Tasks_via_Haptic_Teleoperation_of_a_Wheeled_Humanoid/Heavy_Lifting_Tasks_via_Haptic_Teleoperation_of_a_Wheeled_Humanoid.html> |
| arXiv | <https://arxiv.org/abs/2505.19530> |
| 作者 | Amartya Purushottam、Jack Yan、Christopher Yu、Joao Ramos（UIUC） |
| 发表 | 2025 年 5 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这项工作把重载移动操作的难点从「机器人自己稳住」挪到「让操作者感受得到」：力触觉回路加上可调平衡辅助，是轮式人形做 DMM 的务实中间态。**

- 真正起作用的机制是 **实时力旋量与平衡线索回传**，闭合「人感知 ↔ 机器人环境交互」的回路；纯自主难、纯手动遥操作又难维持平衡，本文落点正在两者之间。
- 分工映射是另一半设计：身体管姿态与移动、手臂管操作，让操作者的自然动作经 HMI 全身重定向到机器人。
- 平衡辅助被做成 **可调量**（手动或自动调节对负载扰动的倾斜），本质是在「操作者掌控感」与「系统稳定性」之间留一个旋钮，而不是替操作者一次性做决定。
- 适用边界：验证规模是至多 **2.5 kg（机器人质量 21%）** 的杠铃/箱子，平台是可调高度的轮式人形，不宜外推到足式平台或更高负载。
- 本页只是深读笔记的笔记摘要，量化 benchmark 与消融以深读笔记和论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。
- [移动操作](../tasks/loco-manipulation.md) — 延伸阅读，对照移动与操作协同任务。

## 关联页面

- 分类父节点：[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_heavy-lifting-tasks-via-haptic-teleoperation-of.md](../../sources/papers/humanoid_pnb_heavy-lifting-tasks-via-haptic-teleoperation-of.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/Heavy_Lifting_Tasks_via_Haptic_Teleoperation_of_a_Wheeled_Humanoid/Heavy_Lifting_Tasks_via_Haptic_Teleoperation_of_a_Wheeled_Humanoid.html>
- 论文：<https://arxiv.org/abs/2505.19530>
- [arXiv PDF](https://arxiv.org/pdf/2505.19530)：已通读方法部分（实验与附录以略读为准）：§II 背景、§III（方法）、§IV 实验设定（结果与讨论略读）

## 推荐继续阅读

- [机器人论文阅读笔记：Heavy lifting tasks via haptic teleoperation of a wheeled humanoid](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/Heavy_Lifting_Tasks_via_Haptic_Teleoperation_of_a_Wheeled_Humanoid/Heavy_Lifting_Tasks_via_Haptic_Teleoperation_of_a_Wheeled_Humanoid.html)
