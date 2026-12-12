---
type: entity
tags: ['paper', 'humanoid', 'loco-manipulation', 'behavior-tree', 'affordance-template', 'runtime-editing']
status: complete
updated: 2026-09-15
arxiv: "2609.01518"
summary: "IHMC/UWF（arXiv:2609.01518）：机载 Affordance Template + 行为树 + 可运行时编辑场景动作；全身控制并发行走与操作；H1-2/Alex 推门 34 s、六球分拣 45 s（扰动）；未见官方代码。"
related:
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ./paper-bridge-humanoid.md
  - ../concepts/behavior-tree-vla-orchestration.md
sources:
  - ../../sources/papers/ihmc_fast_resilient_locom_manipulation_arxiv_2609_01518.md
original:
  - ../../sources/papers/last500-20261212-rank-351.md
---

# IHMC 快速抗扰可编辑人形 loco-manipulation 系统

**IHMC Fast Resilient Loco-Manipulation System**（[arXiv:2609.01518](https://arxiv.org/abs/2609.01518)）由 **佛罗里达人机认知研究所（IHMC）、西佛罗里达大学（UWF）** 提出（公众号周更 ingest 见 [策展索引](../../sources/blogs/wechat_shenlan_weekly_papers_2026-09-04.md)）。

## 一句话定义

人形 loco-manipulation 的速度与韧性，可以来自 **行为架构本身**——而不只是更大的策略网络。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AT | Affordance Template | 目标中心可操作区域模板 |
| BT | Behavior Tree | 行为树组织逻辑与子树复用 |
| WBC | Whole-Body Control | 并发身体运动与行走的低层执行 |

## 为什么重要

工业/应急场景需要 **小时级** 改行为而非 **天级** 重训；IHMC 把感知、接触、行走与操作员 UI 绑成 **机载可编辑** 闭环。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 佛罗里达人机认知研究所（IHMC）、西佛罗里达大学（UWF） |
| **开源** | 见 [工程实践](#工程实践) |

## 核心原理

系统组合 **object-centric Affordance Templates**、**行为树** 与 **behavior scene / primitive scene actions**：操作员 UI 与机器人状态持续同步，可在运行时修补逻辑与感知。动作原语经 **全身控制器** 并发执行行走与上身运动。

### 流程总览

```mermaid
flowchart LR
  ui[操作员 UI] --> bt[行为树]
  bt --> at[Affordance Templates]
  at --> scene[场景动作/感知]
  scene --> wbc[全身控制器]
  wbc --> robot[H1-2 / Alex]
```

## 源码运行时序图

**不适用** — 截至 **2026-09-07** 无可运行官方代码（或本文为硬件/协议类工作）。

## 工程实践

| 项 | 说明 |
|----|------|
| 开源状态 | 见论文摘录与项目页核查结论 |
| 复现入口 | 以 arXiv 为准 |

## 实验与评测

| 任务 | 结果 |
|------|------|
| 推门穿越 | **34 s**（Alex） |
| 六球按色分拣 | **45 s**（人类扰动下） |
| 九球双桌 | **2 min 8 s** |
| 行为创作 | 专家数小时内从零或改编行为 |

## 结论

**架构即能力：** 可运行时编辑的行为树 + 模板化感知，让人形 loco-manipulation 在真机上达到与近期 RL 门策略可比的 **速度**，并保留 **扰动韧性** 与 **快速任务变体** 能力。

1. 推门时间与文献中学习型人形门策略 **同量级竞争**。
2. 六类任务变体覆盖门、分拣、双桌等；强调 **operator-in-the-loop** 修复。
3. Alex：29 DoF 全电驱 + 头部双目 + PSYONIC 手，**无外部跟踪**。
4. 贡献在 **runtime 结构**，非新学习算法。
5. 未见开源栈——复现依赖 IHMC 内部系统。

## 与其他工作对比

同样要「人形又快又抗扰地干活」，分歧在 **能力放在哪一层**：

| 路线 | 能力载体 | 改一个新任务变体要多久 | 抗扰来自 | 与本文 |
|------|----------|------------------------|----------|--------|
| **本文（IHMC）** | **运行时可编辑的 BT + Affordance Template** | **小时级**（专家在 UI 里改） | [WBC](../concepts/whole-body-control.md) 并发行走/操作 + operator-in-the-loop 修补 | 本页；贡献是 **runtime 结构**，不含新学习算法 |
| 端到端 RL 门/操作策略 | 策略网络权重 | **天级**（重训 + sim2real） | 策略自身鲁棒性 | 论文称推门 34 s 与文献中学习型门策略 **同量级**；但那是 **跨论文自报数字对比**，非同台实验 |
| VLA / 大模型编排 | 预训练模型 + 提示 | 取决于数据与微调 | 模型泛化 | 二者可合流，见 [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md)：BT 提供可审计骨架，VLA 填语义 |
| [MoveIt 2](./moveit2.md) / BehaviorTree.CPP | 规划栈 + 通用 BT 库 | 取决于集成 | 规划与重规划 | **页内明说未做实验对照**——「更快」的宣称对这条基线尚未验证 |

**证据分级提醒：** 本页所有时间数字（34 s / 45 s / 2 min 8 s）都来自 **作者自报演示**，且复现依赖 IHMC 内部未开源栈。可迁移的是架构主张——「任务变体多、需要现场改逻辑」的场景，可编辑 BT 优于重训——而不是这些具体秒数。

## 局限与风险

未与 MoveIt/BehaviorTree.CPP 等做实验对照；数字来自自报演示与文献表。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，对照机器人操作任务。
- [loco-manipulation](../tasks/loco-manipulation.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [paper-bridge-humanoid.md](./paper-bridge-humanoid.md)
- [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md)
- [MoveIt 2](./moveit2.md) — 未被实验对照的通用规划栈基线

## 参考来源

- [ihmc_fast_resilient_locom_manipulation_arxiv_2609_01518.md](../../sources/papers/ihmc_fast_resilient_locom_manipulation_arxiv_2609_01518.md)
- [公众号周更策展](../../sources/blogs/wechat_shenlan_weekly_papers_2026-09-04.md)

## 推荐继续阅读

- [https://arxiv.org/abs/2609.01518](https://arxiv.org/abs/2609.01518)


## 一手证据核对：平台、行为图与实机扰动场景

设计把技能转换、条件检查和动作执行分开；文中有人为扰动行为链，观察系统是否恢复而非只给单步执行。

节奏、外部扰动和工程约束依赖作者平台；不把示例推广成自动安全恢复保证。

- [原文核对归档](../../sources/papers/last500-20261212-rank-351.md)。
