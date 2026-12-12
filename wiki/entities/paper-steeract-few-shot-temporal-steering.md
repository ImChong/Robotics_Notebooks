---
type: entity
project_id: steeract-few-shot-temporal-steering
tags: [paper, action-model, activation-steering, few-shot-adaptation]
status: complete
updated: 2026-12-12
arxiv: "2610.25632"
project: "https://steeract.github.io"
related:
  - ../entities/unifolm-world-model-action.md
  - ../entities/paper-hint-robot-manipulation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
sources:
  - ../../sources/papers/inbound200-20261212-279-paper-steeract-few-shot-temporal-steering.md
  - ../../sources/papers/steeract_arxiv_2610_25632.md
  - ../../sources/sites/steeract.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "SteerAct 从每任务 24 条带结果标签的 rollout 中选择稀疏特征，以时间描述符在推理时调节冻结动作模型激活；论文摘要报告成功率较未引导模型提高约 10%。"
original: ../../sources/papers/inbound200-20261212-279-paper-steeract-few-shot-temporal-steering.md
---

# SteerAct：少样本时间维动作引导

## 一句话定义

SteerAct 用少量成功与失败 rollout 找到区分任务结果的稀疏特征，再按该特征的时间演化引导冻结动作模型的推理激活。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SAE | Sparse Autoencoder | 从预训练表征中提取候选稀疏特征 |
| TA | Temporal Descriptor | 描述特征局部激活顺序分布的时间表征 |
| WAM | World Action Model | 结合世界预测或动作生成能力的机器人模型 |
| π0.5 | pi-zero point five | 论文评测中的预训练机器人动作模型 |

## 为什么重要

部署后的动作模型可能在特定任务上表现不足，但重新训练模型权重代价很高。SteerAct 探索通过小批量结果反馈来调节内部激活，在保持原权重冻结的情况下做任务适配。

## 流程总览

```mermaid
flowchart TD
    subgraph OFF["离线: 参考构建与特征选择"]
        A["少量带成败标签的参考 rollout (每任务 24 条)"] --> B["冻结动作模型隐状态 → 共享预训练 SAE 编码<br/>得到稀疏特征及其解码器方向"]
        B --> C["各候选特征的激活强度历史 y"]
        C --> D["时间描述符: 序数模式 (两种间隔的三元组)<br/>6 种模式频率 + 熵 + 并列比例 + 可用指示 = 18 维"]
        D --> E["按成败分组建成功库 BS 与失败库 BF"]
        E --> F["选成败分离度最大的特征 f*<br/>保留其解码器方向 d 与两个参考库"]
    end
    subgraph ON["在线: 参考引导的转向"]
        G["每个决策步: 编码隐状态, 追加 f* 当前强度 yt<br/>计算观测前缀的描述符 vt"] --> H{"支持门: 采样描述符落在参考邻域内<br/>的比例 ≥ τm?"}
        H -- "否" --> Z["αt = 0, 不干预"]
        H -- "是" --> I{"失败门: 与失败库的距离 DF<br/>< 与成功库的距离 DS?"}
        I -- "否" --> Z
        I -- "是" --> J["在系数网格上搜索 αt<br/>使预测描述符最接近成功库"]
        J --> K["隐状态加 αt·d (固定方向, 对目标 token 同一系数)"]
        Z --> L["冻结动作模型生成动作"]
        K --> L
    end
    F --> G
    L --> G
```

图依据：论文 §3 Methodology (3.1-3.4) / Fig.3 / 式(1)-(6)

## 核心原理

离线阶段以成功与失败轨迹比较时间描述符，从稀疏自编码器提供的候选特征中挑选单一任务特征，并构造参考库。在线执行时，系统比较当前特征的时间描述符与成功/失败参考，判断何时、以多大 steering coefficient 增减激活。

## 评测与结果

论文摘要报告在 π0.5、Fast-WAM、RoboTwin 2.0、DexJoCo 和真实操作任务上的评估；每任务仅需 **24 条**结果标注 rollout，相对未引导模型的任务成功率提升约 **10%**。完整实验表应核实指标范围与统计口径。

## 与其他工作对比

与常规微调相比，SteerAct 保持动作模型权重冻结；与固定层、固定时间的激活编辑相比，它先选出任务相关稀疏特征，再按时间演化动态决定介入时机和强度。

## 工程实践与开源状态

| 项目 | 现状 |
|------|------|
| 离线数据 | 成功与失败结果标签的 rollout |
| 在线调节 | 稀疏特征时间描述符 + steering coefficient |
| 权重更新 | 不更新动作模型权重 |
| 代码 | arXiv 摘要称项目页提供代码和演示；本次未核验到独立 GitHub 仓库链接 |

### 源码运行时序图

**不适用：** 暂未核验到官方仓库或可运行入口，项目页访问后补充。

## 局限与风险

- 方法依赖可比较的成功/失败参考轨迹与稀疏特征质量。
- 每任务 24 条 rollout 的结果不代表所有任务、平台和数据条件均可达到同等增益。
- 推理时调节仍需验证实时性、对观测噪声的敏感度和异常恢复。
- 项目页虽被论文摘要列为代码/演示入口，但仓库链接与许可证仍待确认。

## 结论

**SteerAct 把少样本任务适配转化为推理时的时间维激活引导，避免直接更新预训练动作模型参数。**

- 复现时先确认特征选择和成功/失败参考库是否可稳定构建。
- “24 条”是每任务带结果标签的 rollout 数；“约 10%”应按论文中对应成功率定义解释。
- 不更新模型权重可降低微调成本，但不等于无需额外推理计算或不会产生任务偏差。
- 在确认官方代码与许可证前，把该条目视为论文方法记录，不作为可直接部署的软件包。

## 关联页面

- [UnifoLM 世界模型动作](../entities/unifolm-world-model-action.md) — 动作模型家族与接口
- [HINT 长程操作](../entities/paper-hint-robot-manipulation.md) — 基于部署时意图控制的操作方法
- [VLA（Vision-Language-Action）](../methods/vla.md)：SteerAct 在推理期基于时间描述符动态调节冻结 π0.5 等动作模型的稀疏激活，实现不更新权重的少样本适配。
- [Manipulation](../tasks/manipulation.md)：该工作在 RoboTwin 2.0、DexJoCo 及真机操作任务上利用每任务 24 条标注轨迹提升了操作策略成功率。

## 参考来源

- [原文核对摘要](../../sources/papers/inbound200-20261212-279-paper-steeract-few-shot-temporal-steering.md)：表 2 冻结 π0.5 后，三项实机任务汇总成功率由 Base 的 31.1% 提升到 Enc 的 52.2%，强对照 DrVLA 为 40.0%；Dec 是 33.3%。这比较的是所评三项任务与具体引导位置，不表明所有新任务都能采用相同时间扰动。

- [SteerAct 论文摘录](../../sources/papers/steeract_arxiv_2610_25632.md)
- [SteerAct 项目页归档](../../sources/sites/steeract.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.25632)：已通读方法部分（实验与附录以略读为准）：§3 方法（SAE、时间描述符、离线特征选择、在线支持门/失败门/转向系数），§4.1 实验设置

## 推荐继续阅读

- [SteerAct arXiv](https://arxiv.org/abs/2610.25632)
- [SteerAct 项目页](https://steeract.github.io)
