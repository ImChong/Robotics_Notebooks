---
type: entity
tags: [paper, manipulation, motion-planning, dexterous]
status: complete
updated: 2026-12-12
arxiv: "2609.29021"
related:
  - ../overview/embodied-research-12-papers-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-173.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-173.md
  - ../../sources/papers/camp-arm-hand-motion-planning_arxiv_2609_29021.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md
summary: "CAMP（arXiv:2609.29021）：约束空间内臂-手协同规划；分层手搜索+手臂松弛+粗到细联合优化。"
---

# CAMP

**CAMP**（*Cooperative Arm–Hand Motion Planning in Constrained Spaces*，[arXiv:2609.29021](https://arxiv.org/abs/2609.29021)，[项目页](https://camp-armhand.github.io/)）收录自 [具身智能小站 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)。

## 一句话定义

**狭窄空间里手臂与手指必须协同让路——CAMP 用分层手搜索与联合优化避免臂手分开规划导致的不可行解。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| IL | Imitation Learning | 模仿学习 |
| SR | Success Rate | 任务成功率 |
| WM | World Model | 世界模型 |

## 为什么重要

- 纳入 [12 篇具身研究清单](../../wiki/overview/embodied-research-12-papers-technology-map.md) 主线，与同期 VLA / 接触 / 规划 / 安全论文可横向对照。
- 公众号强调的可操作读法：先看 **任务信息需求**（如 PolyUMI 旋灯泡仍以视觉最优）与 **评测口径**（如 Self-Adaptive 多 trial、BeyondRetarget 仿真片段非真机 SR）。
- 开源状态（步骤 2.5）：**待发布**。

## 流程总览

```mermaid
flowchart TD
    IN["输入：起止构型 q_init / q_goal、障碍物 O"] --> RRT["臂空间规划：RRT-Connect 生成候选参考路径集 Pa"]
    RRT --> LAYER["臂路径分层：按路径进度 t 离散成有序层，每层以该处臂构型为参考"]
    LAYER --> HRRT["分层双向 Hand-RRT：每层在 feasible hand fiber 内采样手构型并逐层连接"]
    HRRT --> MID{"层间插值中点是否碰撞？"}
    MID -->|是| RELAX["局部臂-手重规划：联合调整手构型与有界臂偏移 δa"]
    MID -->|否| ENC
    RELAX --> ENC["VMP 编码：正则化最小二乘拟合得初始权重 W0 = (Wa,0, Wh,0)"]
    ENC --> COARSE["粗优化：多候选并行，迭代预算 Kc，侧重降低碰撞/约束违反，偏手部修正"]
    COARSE --> RANK["丢弃数值无效候选，按约束满足与轨迹质量排序，取前 Nf 个"]
    RANK --> FINE["细优化：迭代预算 Kf，提高轨迹质量权重，放松对初始臂权重的约束"]
    FINE --> DEC["VMP 解码并选出质量最优轨迹 τ*"]
```

图依据：论文 §III-A~D、Algorithm 1 / Fig.3

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.29021](https://arxiv.org/abs/2609.29021) |
| **项目页** | https://camp-armhand.github.io/ |
| **代码** | 截至入库日未列 |
| **开源** | **待发布** |

## 实验与评测（公众号口径）

- 指标与消融以 [公众号盘点](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md) 与 **原文 PDF** 为准；本页不复制整表。
- 读复现前先核对：样本规模、是否仿真/真机、是否允许多次 attempt。

## 源码运行时序图

**不适用**（截至 2026-09-26 项目页未提供可运行官方代码仓库；见 [sources/papers/camp-arm-hand-motion-planning_arxiv_2609_29021.md](../../sources/papers/camp-arm-hand-motion-planning_arxiv_2609_29021.md)）。

## 结论

**总判：CAMP 适合作为「狭窄空间里手臂与手指必须协同让路——CAMP 用分层手搜索与联合优化避免臂手分开…」方向的入口页；细节以 arXiv 与项目页为准。**

1. 与 [12 篇技术地图](../overview/embodied-research-12-papers-technology-map.md) 对照选型，避免与同名不同 arXiv 的工作混淆（如 RAPID vs RAPID-VLM-RL）。
2. 开源为 **待发布** 时优先从项目页 Code 区核实，再写复现计划。
3. 长程 / 部署类条目（AdaHVLA、HarnessPAI、Self-Adaptive VLA）同时记录 **成功率定义** 与 **失败恢复预算**。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| 解耦规划（先臂路径、后手运动） | 简单但会漏掉「沿途需臂手协同调整」的可行解；CAMP 用 **feasible hand fibers** 刻画每个臂构型下的无碰手构型集合来保留这种耦合 |
| 联合臂手高维构型空间直接规划 | 能捕获耦合，但搜索空间暴涨、碰撞约束非凸；CAMP 走 **分层手搜索 + 局部臂松弛** 生成候选，再用端点保持的 **VMP** 紧凑表示做粗到细联合优化 |
| [Dual Process Motion Planning](./paper-dual-process-motion-planning.md) | 神经 System-1 + MPC/CBF 符号 System-2 动态调度；CAMP 是纯规划/优化路线，不含学习策略 |
| [人形 loco-manip TAMP](./paper-notebook-task-and-motion-planning-for-humanoid-loco-manip.md) | 任务层 + 运动层联合；CAMP 只攻运动层的 **臂–手耦合**，六个受限仿真任务规划成功率 **84.2–98.5%**（摘要口径） |

## 工程实践

复核时保持环境、碰撞几何、初始状态和相同规划预算，比较共同可行和独立可行。

## 局限与风险

几何与配置可行不是接触力或实时安全保证，实验也未覆盖任意执行器。

### 原文核对：证据与适用边界

§II 将给定手臂配置时可行手部状态描述为纤维，§IV 专门把联合规划与解耦规划进行对照。

几何与配置可行不是接触力或实时安全保证，实验也未覆盖任意执行器。

## 关联页面

- [具身研究 12 篇技术地图](../overview/embodied-research-12-papers-technology-map.md)
- [Manipulation](../tasks/manipulation.md)
- [VLA](../methods/vla.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-173.md)

- [camp-arm-hand-motion-planning 论文归档](../../sources/papers/camp-arm-hand-motion-planning_arxiv_2609_29021.md)
- [公众号 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.29021)：已通读方法部分（实验与附录以略读为准）：§II 问题表述（feasible hand fiber）、§III 方法（A 至 D）

## 推荐继续阅读

- [arXiv:2609.29021](https://arxiv.org/abs/2609.29021)
- [项目页](https://camp-armhand.github.io/)
