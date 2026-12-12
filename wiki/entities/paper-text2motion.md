---
type: entity
tags: [paper, llm, planning, manipulation]
status: complete
updated: 2026-12-12
arxiv: "2303.12153"
related:
  - ./paper-llm-p.md
  - ./paper-autotamp.md
sources:
  - ../../sources/papers/health-rank500-378-text2motion.md
  - ../../sources/blogs/wechat_lumina_embodied_practice_part1_llm_planner_2026-09-20.md
summary: "Text2Motion（arXiv:2303.12153）：LLM 提出技能序列、几何可行性规划验证并选择，构造任务级+运动级计划。"
original: ../../sources/papers/health-rank500-378-text2motion.md
---

# Text2Motion

**Text2Motion**（[arXiv:2303.12153](https://arxiv.org/abs/2303.12153)）收录于 Lumina [Embodied-AI-Guide 微信专辑](../../wiki/overview/embodied-ai-guide-wechat-album-curator.md)。本页为独立详情节点；实验数字以原文为准。

## 一句话定义

**自然语言指令 → LLM 预测符号目标并提出技能序列（shooting / greedy-search 混合）→ 几何可行性规划验证，返回已验证可达目标的技能序列（依据 arXiv:2303.12153v5 摘要、§4）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| LLM | Large Language Model | 大语言模型 |
| IL | Imitation Learning | 模仿学习 |
| BC | Behavior Cloning | 行为克隆 |

## 为什么重要

将自然语言整理成可检验的机器人技能计划。

## 流程总览

```mermaid
flowchart TD
    I["输入：自然语言指令 i + 环境状态（转成自然语言）"]
    G["Goal prediction<br/>LLM 预测满足指令的有效目标状态集合"]
    subgraph H["Text2Motion 混合规划器（规划全部在执行之前完成）"]
        SH["Shooting：LLM 先提出完整技能序列<br/>再由几何可行性规划（STAP）评估"]
        OK1{"找到达成目标的可行序列？"}
        GS["Greedy-search 单步：LLM 提出 K 个候选技能<br/>几何可行性规划评估各候选<br/>取 LLM 分数 × 可行性分数最高者加入当前计划"]
        OOD["Q 值集成方差超阈值的 OOD 技能被剔除"]
        PRED["用几何可行性规划器的动力学模型预测后继状态"]
        OK2{"后继状态满足预测目标？"}
        SH --> OK1
        OK1 -->|"否 (planning failure)"| GS
        OOD --> GS
        GS --> PRED --> OK2
        OK2 -->|"否，从新状态继续，至最大深度 d_max"| SH
    end
    R["返回技能序列 → 机器人依序执行学得技能"]
    I --> G --> SH
    OK1 -->|"是"| R
    OK2 -->|"是"| R
```

图依据：论文 §3.2–3.3、§4（Fig. 2、Fig. 3、Algorithm 3）、§4.5。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 斯坦福大学（计算机系；航空航天系）：Lin、Agia 等，Bohg 组（依据 v5 作者页脚） |
| **arXiv** | [2303.12153](https://arxiv.org/abs/2303.12153) |
| **开源** | 论文给出项目页 sites.google.com/stanford.edu/text2motion（代码仓库论文未写明，待核实） |

## 实验与评测

- **本页为索引级节点**（Lumina Embodied-AI-Guide 微信专辑）：正文固化定位与开源边界，**未转存原文实验表**。
- **回原文须核对的证据**：各任务族上 Text2Motion / shooting / greedy-search 与 saycan-gs、innermono-gs 的成功率（论文 §5.5–5.6）。
- **读法：** 先对齐本体、任务集与成功判定，再读任何数字；勿把专辑摘要当实验结论。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **对照工作** | 论文实验基线为 SayCan 与 Inner Monologue 的改造版（saycan-gs、innermono-gs；§5），并含自身 shooting / greedy-search 消融；论文未与 [LLM+P](./paper-llm-p.md) / [AutoTAMP](./paper-autotamp.md) 比较，这两者仅为站内同族（LLM 辅助任务/运动规划）参照 |
| **横比口径** | 论文摘要：长程任务成功率 82%，此前最佳语言规划方法 13%；口径以原文任务集（§5.4）为准，换技能库 / 规划器须重测。 |
| **开源状态** | **待核实** — 复现前以项目页 / 官方仓实际链接为准 |

## 结论

Text2Motion 与 LLM+P/AutoTAMP 在站内同属 LLM 辅助规划（论文本身未与后两者比较）。

- 关键点：LLM 只负责提技能与预测目标，几何可行性（Q 函数 + 几何可行性规划）负责验证，跨技能的几何依赖在搜索中被显式解决
- 长程任务靠 shooting 先试、失败转 greedy-search 逐步扩展

## 源码运行时序图

**不适用**

## 工程实践

分别核对符号目标是否合题、几何参数是否可行、执行后是否真达成。

## 局限与风险

有限技能库及启发量依赖任务环境，不能把语言合理性视为物理成功。

## 一手资料复核

方法为语言推断出的符号目标生成候选策略，利用技能可行性启发量约束可执行性，并检验规划是否达到目标。

有限技能库及启发量依赖任务环境，不能把语言合理性视为物理成功。

## 关联页面

- [paper-llm-p](./paper-llm-p.md)
- [paper-autotamp](./paper-autotamp.md)
- [Manipulation](../tasks/manipulation.md)：Text2Motion 面向自然语言指令驱动的长程桌面操作任务，生成满足几何可达性的多步技能执行序列。
- [Agent Planning and Feedback Loops · 智能体规划与反馈执行](../methods/agent-planning-feedback.md)：该框架由 LLM 预测目标并提出技能序列，再结合几何可行性规划器反馈迭代筛选出可执行的混合规划方案。

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-rank500-378-text2motion.md)

- [wechat_lumina_embodied_practice_part1_llm_planner_2026-09-20.md](../../sources/blogs/wechat_lumina_embodied_practice_part1_llm_planner_2026-09-20.md)
- 核对（2026-11-02）：对照 arXiv:2303.12153v5（Autonomous Robots 特刊）摘要、§4–§5：原「文本→结构化运动目标→经典规划器求轨迹」改为 LLM 提技能序列+几何可行性规划；补机构（斯坦福）与项目页；「对照工作」改为论文实际基线 SayCan / Inner Monologue；流程图与论文一致（含 shooting 失败转 greedy-search、LLM 预测目标状态），未改。
- [arXiv PDF](https://arxiv.org/pdf/2303.12153)：已通读方法部分（实验与附录以略读为准）：§3 Problem setup / planning objective、§4 Methods（§4.1 Goal prediction、§4.2–4.4 shooting / greedy-search / Text2Motion、§4.5 OOD detection）

## 推荐继续阅读

- [arXiv:2303.12153](https://arxiv.org/abs/2303.12153)
