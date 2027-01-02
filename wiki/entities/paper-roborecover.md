---
type: entity
tags: [paper, benchmark, manipulation, vla, evaluation, recovery]
status: complete
updated: 2027-01-02
arxiv: "2609.28952"
code: "https://github.com/RUCKBReasoning/RoboRecover"
summary: "RoboRecover（2609.28952）：从执行偏差后的中间状态评测策略恢复；LIBERO 200 场景下正常起点与恢复排名不一致。"
original: ../../sources/papers/roborecover_arxiv_2609_28952.md
sources:
  - ../../sources/papers/roborecover_arxiv_2609_28952.md
  - ../../sources/repos/roborecover.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md
related:
  - ../overview/embodied-research-12-papers-recover-wam-technology-map.md
  - ../tasks/manipulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Yang Li"
  - "Chen Zhao"
  - "Zhuoran Wang"
  - "Jiankang Wang"
  - "Chao Shao"
  - "Yihan Lin"
  - "Haitao Shen"
  - "Jing Zhang"
---

# RoboRecover

**RoboRecover: Benchmarking Robot Policy Recovery under Execution Deviations**（[arXiv:2609.28952](https://arxiv.org/abs/2609.28952)）收录自 [具身智能小站 12 篇盘点（恢复/WAM 专题）](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)。

> 署名核对（2027-01-02）：[arXiv:2609.28952v1 作者元数据](https://arxiv.org/abs/2609.28952v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**动作前缀回放固定偏差起点，测策略能否修复关系并完成原任务——把「从头成功」与「出错后继续」拆成两个维度。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SR | Success Rate | 任务成功率 |
| WAM | World Action Model | 联合预测未来观测与动作 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

- 纳入 [12 篇技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md) 与同期失败恢复、异步 WAM、接触感知、持续学习、安全 RL 条目横向对照。
- 步骤 2.5 开源结论：**已开源**。

## 流程总览

```mermaid
flowchart TD
    subgraph SRC["候选轨迹来源（偏差均来自机器人与环境的动态交互，不直接编辑仿真状态）"]
        NAT["Natural：多个源策略的失败轨迹"]
        PERT["Action-Perturbed：前 150 步对动作 x/y/z 加均匀噪声"]
        HUM["Human-Constructed（仅 LIBERO）：SpaceMouse 人为制造偏差并完成任务以验证可恢复"]
    end
    NAT --> ANN
    PERT --> ANN
    HUM --> ANN
    ANN["三名标注者标注 recovery point 与 Stage / Deviation Type，多数投票，无共识则剔除"] --> DIFF["策略难度过滤：4 个参考策略 × 5 次试验，保留 2–18 次成功（恢复率 10%–90%）"]
    DIFF --> REPLAY["回放一致性检查：末端/物体位置偏差 < 2 mm，末 5 帧 RGB 平均 SSIM > 0.99，辅以人工抽查"]
    REPLAY --> SPLIT["固定 800/200 训练/测试划分（每平台 1000 个场景）"]
    SPLIT --> EVAL["评测：重置环境 → 回放动作前缀 a<t 到达 recovery state → 候选策略以原指令继续任务，至多 S 步新交互"]
    EVAL --> METRIC["统计恢复结果，并与初始状态评测对比"]
```

图依据：论文 §3（问题表述）、§4.2–4.4（场景构建、标注、过滤）/ Fig.1–2；此为基准的构建与评测协议，非策略方法

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.28952](https://arxiv.org/abs/2609.28952) |
| **项目页** | — |
| **代码** | https://github.com/RUCKBReasoning/RoboRecover |
| **开源** | **已开源** |

## 实验与评测（公众号口径）

- 指标与数字以 [公众号盘点](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md) 与 **原文 PDF** 为准；读复现前核对仿真/真机与 attempt 定义。
- RoboRecover：UniFOLM 正常 98.83% vs 恢复 48.00%；π₀.₅ 94.17% vs 64.40%（LIBERO 固定 200 场景，公众号口径）。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [LIBERO](./libero-benchmark.md) | 标准套件从 **理想初态** 测 SR；RoboRecover 在 LIBERO 固定 200 场景上用 **动作前缀回放** 造偏差起点，把「从头成功」与「出错后继续」拆开报 |
| [LIBERO-Recover](./paper-libero-recover.md) | 同为 LIBERO 系恢复评测：LIBERO-Recover 的失败态来自 SOTA 模型 **真实 rollout** + VLM 定位、L1–L4 分级并附人类恢复 demo；RoboRecover 用 **动作前缀回放固定** 偏差起点。两者都指向「正常起点排名 ≠ 恢复排名」 |
| [PRM-as-a-Judge](./paper-prm-as-a-judge.md) | 同样质疑单一 SR：PRM-as-a-Judge 改 **指标**（进度曲线 / OPD）；RoboRecover 改 **评测起点**，指标仍是 SR |
| [ReflexVLA / ReflexBench](./paper-reflexvla.md) | 把 **决策时延** 写进评测；RoboRecover 把 **执行偏差** 写进评测——都是静态 LIBERO 分数不能蕴含的维度 |
| [Query：具身大模型评测基准选型](../queries/embodied-eval-benchmark-selection-loop.md) | 落在 **③ 策略任务成功率评测层**：补「SR 均值掩盖长尾失败」一类误判；UniFOLM 98.83%→48.00% 与 π₀.₅ 94.17%→64.40%（公众号口径）的排名反转即是例证 |

## 结论

**总判：RoboRecover 适合作为「动作前缀回放固定偏差起点，测策略能否修复关系并完成原任务——把「从头成功」与「出错后继续」拆成两个维度。…」方向的入口页；机制细节以 arXiv 与项目页为准。**

1. 与 [12 篇技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md) 对照，避免与其它 arXiv 混淆。
2. 开源为 **已开源** 时从项目页/GitHub 再核实一次再写复现计划。
3. 涉及异步 WAM 或恢复评测时，同时记录 **正常起点 SR** 与 **偏差后恢复率**（若适用）。


## 源码运行时序图

**不适用**（请按 GitHub README 入口自行补 sequenceDiagram；入库日未逐仓核对）。
## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [具身研究 12 篇（恢复/WAM）技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md)
- [Manipulation](../tasks/manipulation.md)
- [Query：具身大模型评测基准选型](../queries/embodied-eval-benchmark-selection-loop.md) — ③ 策略任务成功率评测层：从执行偏差起点测恢复 SR，补「正常起点 SR 均值掩盖出错后能否继续」的盲区
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：对照从执行偏差中间态出发测试策略恢复率的可复现具身基准评测方法。

## 参考来源

- [论文归档](../../sources/papers/roborecover_arxiv_2609_28952.md)
- [RoboRecover 仓库归档](../../sources/repos/roborecover.md)
- [公众号 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.28952)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 问题表述、§4 RoboRecover 基准（4.1 至 4.4）、§5.1 实验设定；§5 其余结果与恢复干预（Reversion/Correction）仅略读

## 推荐继续阅读

- [arXiv:2609.28952](https://arxiv.org/abs/2609.28952)
- [GitHub 仓库](https://github.com/RUCKBReasoning/RoboRecover)
