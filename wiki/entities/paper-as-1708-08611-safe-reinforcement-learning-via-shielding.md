---
type: entity
tags: [paper, curated-index, awesome-sim2real, longchao-sim2real]
status: complete
updated: 2027-01-02
arxiv: "1708.08611"
summary: "LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Space Scale。 本页是清单索引，细节以原文为准。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/lc_awesome_sim2real_1708_08611_safe-reinforcement-learning-via-shieldin.md
  - ../../sources/papers/lc_awesome_sim2real_catalog.md
  - ../../sources/repos/awesome-sim2real.md
original: ../../sources/papers/lc_awesome_sim2real_1708_08611_safe-reinforcement-learning-via-shieldin.md
authors:
  - "Mohammed Alshiekh"
  - "Roderick Bloem"
  - "Ruediger Ehlers"
  - "Bettina Könighofer"
  - "Scott Niekum"
  - "Ufuk Topcu"
institutions: [ut-austin]
---

# Safe reinforcement learning via shielding

**Safe reinforcement learning via shielding** 收录于 [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real) **第 018/139** 篇，分组 **Action / Action Space Scale**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:1708.08611v2 作者元数据](https://arxiv.org/abs/1708.08611v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/1708.08611v2) 中明确匹配的已注册机构：University of Texas at Austin。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Space Scale。 本页是清单索引，细节以原文为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| MDP | Markov Decision Process | 状态–动作–转移–奖励形式化 |
| DR | Domain Randomization | 域随机化 |
| FM | Foundation Model | 大模型/基础模型增强迁移 |

## 为什么重要

- LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Space Scale。 本页是清单索引，细节以原文为准。
- 想横向对照同一分组的其他工作，可以从 [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md) 逐条展开。
- 顺着列表实体 [AwesomeSim2Real](../entities/awesome-sim2real.md) 与站内 Sim2Real 方法/任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    SPEC["安全规范 φs（safety fragment 的时序逻辑 / 确定性安全自动机）"] --> PROD
    ABS["环境 MDP 的抽象 φM"] --> PROD
    PROD["构造安全博弈 G（规范自动机 × 抽象的乘积）"] --> SOLVE["标准安全博弈求解，得到胜区 W"]
    SOLVE --> SHIELD["由 W 合成 shield（反应式系统，保证正确性与最小干预）"]
    SHIELD --> PRE
    SHIELD --> POST
    subgraph PRE["先置 shield（Preemptive，§5.1）"]
        direction TB
        P1["每步 shield 给出安全动作列表"] --> P2["学习智能体只在该列表中选动作 a_t"]
        P2 --> P3["环境执行 a_t，返回 s_t+1 与 r_t+1"]
    end
    subgraph POST["后置 shield（Post-posed，§5.2）"]
        direction TB
        Q1["智能体先选动作 a1_t"] --> Q2["shield 监控：a1_t 安全则原样转发，不安全则替换为安全动作 a_t"]
        Q2 --> Q3["环境执行 a_t；智能体据 a_t 与 r_t+1 更新策略"]
    end
```

图依据：论文 §4 / §5.1 / §5.2 / §6（shield 合成与两种放置方式）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 018/139 |
| 分组 | Action / Action Space Scale |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/1708.08611> |

## 核心机制（归纳）

### 策展导读要点

LongchaoDa AwesomeSim2Real 收录；分组 Action / Action Space Scale。 本页是清单索引，细节以原文为准。

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/1708.08611) 为准。
- 横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/lc-awesome-sim2real-technology-map.md) 的 **Action / Action Space Scale** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome 列表可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Safe reinforcement learning via shielding」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Action / Action Space Scale**；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **安全规范前置核验：** 将 Shielding 机制接入强化学习策略前，需对照 `arXiv:1708.08611` 严格形式化定义安全片段 $\varphi_s$、状态抽象粒度与真机硬约束边界，不能以清单导读替代形式化安全证明。

## 源码运行时序图

不适用：本页为 `LongchaoDa/AwesomeSim2Real @ 8bad5c3` 策展清单论文索引节点（清单未绑定独立官方代码仓库）；原理核对请以 `arXiv:1708.08611` 原文为准。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的分组标签当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md) — 延伸阅读，理解策略优化、奖励与部署时延问题。
- 列表实体：[AwesomeSim2Real](../entities/awesome-sim2real.md)
- 技术地图：[AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)
- 方法/任务：[sim2real.md](../concepts/sim2real.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/lc_awesome_sim2real_1708_08611_safe-reinforcement-learning-via-shieldin.md`](../../sources/papers/lc_awesome_sim2real_1708_08611_safe-reinforcement-learning-via-shieldin.md) — 本条目策展摘录
- [`sources/papers/lc_awesome_sim2real_catalog.md`](../../sources/papers/lc_awesome_sim2real_catalog.md) — 列表总表
- [`sources/repos/awesome-sim2real.md`](../../sources/repos/awesome-sim2real.md)
- 论文：<https://arxiv.org/abs/1708.08611>
- [arXiv PDF](https://arxiv.org/pdf/1708.08611)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§4、§5（5.1 / 5.2）、§6；§7 收敛性与 §8 实验仅略读

## 推荐继续阅读

- [AwesomeSim2Real 仓库](https://github.com/LongchaoDa/AwesomeSim2Real)
- [原文](https://arxiv.org/abs/1708.08611)
