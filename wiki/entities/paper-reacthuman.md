---
type: entity
tags: [paper, benchmark, humanoid, mllm]
status: complete
updated: 2027-01-02
arxiv: "2609.10895"
code: https://huggingface.co/datasets/Alan123/reacthuman-benchmark-scaled
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../overview/dexterous-wm-humanoid-14-papers-technology-map.md
sources:
  - ../../sources/papers/inbound200-20261212-262-paper-reacthuman.md
  - ../../sources/papers/reacthuman_arxiv_2609_10895.md
  - ../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md
summary: "17 类事件、1000+ 可复现情景；240 Hz 刚体仿真生成真值；五项诊断指标。"
original: ../../sources/papers/inbound200-20261212-262-paper-reacthuman.md
authors:
  - "Yizhan Li"
  - "Jianxin You"
  - "Mengyang Xiong"
  - "Yinhuan Chen"
  - "Zicheng Zhao"
  - "Dekun Wu"
  - "Dongqing Zhang"
  - "Bang Liu"
---

# ReactHuman（arXiv:2609.10895）

**ReactHuman**（[ReactHuman: A Physics-Grounded Benchmark for Human-Like Reactive Decision-Making in Embodied Multimodal LLMs](https://arxiv.org/abs/2609.10895)）来自 [具身智能小站 14 篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)。17 类事件、1000+ 可复现情景；240 Hz 刚体仿真生成真值；五项诊断指标。

> 署名核对（2027-01-02）：[arXiv:2609.10895v1 作者元数据](https://arxiv.org/abs/2609.10895v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**真正危险的反应要把每个动作执行出来测——突发家庭危险下的物理接地 MLLM 评测。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| WM | World Model | 预测未来观测或表征的动力学模型 |
| IL | Imitation Learning | 模仿学习 |
| RL | Reinforcement Learning | 强化学习 |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

- 纳入本期 **灵巧手 / 世界模型 / 人形控制 / VLA** 主线之一。
- 开源状态：**部分开源**（步骤 2.5 核查，2026-09-11）。
- 与 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    A[自然语言场景描述] --> B[阶段 1 冻结 LLM 语义规划<br/>选定事件族 / 物体 / 房间类型<br/>Objaverse 补充缺失物体]
    B --> C[阶段 2 种子化物理随机化<br/>由整数 seed 决定摆放 / 初速度 / 摩擦 / 光照 / 相机<br/>LLM 不碰数值]
    C --> D[SceneSpec 场景规格]
    D --> E[阶段 3 Genesis 仿真 240 Hz<br/>渲染 3 路同步视角 1280x720 60 fps<br/>由仿真状态导出真值]
    E --> F[被评测 MLLM brain<br/>在冻结观测处给出结构化反应计划<br/>行走指令 + 手部关键帧]
    F --> G[预训练控制器 spine<br/>在仿真人形 body 上执行]
    G --> H[五项指标评分<br/>SAA / Safety Validity / 终点距离 / AIA / HDE]
    E -. 真值 动作标签 撞击点 .-> H
```

图依据：论文 §3.4 Scene Generation and Ground Truth、§4 Metric Suite / Fig. 2（ReactHuman pipeline）。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.10895](https://arxiv.org/abs/2609.10895) |
| **项目页** | https://arxiv.org/abs/2609.10895 |
| **代码/资源** | https://huggingface.co/datasets/Alan123/reacthuman-benchmark-scaled |
| **开源** | **部分开源** |
| **文内指标** | 17 类事件、1000+ 情景；五项诊断指标。 |


## 源码运行时序图

**不适用**（Hugging Face 数据集已发布；仿真/评测代码链以 arXiv 与数据集页为准。）

## 实验与评测

| 项 | 文内口径 |
|----|----------|
| 要点 | 17 类事件、1000+ 情景；五项诊断指标。 |

- **读法：** 本页为清单摘要，上表取自 [公众号盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md) 与项目页；具体对照方法、任务集与逐项指标以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 与其他工作对比

- **纯问答 / 选择题式 MLLM 具身评测** — 只看模型「说得对不对」，不验证动作能否执行；ReactHuman 要求把每个动作 **在 240 Hz 刚体仿真里执行出来** 再判分（物理接地）。
- **成功率单指标的操作 benchmark** — 一个标量掩盖失败原因；ReactHuman 用 **五项诊断指标** 拆开反应决策的不同侧面，覆盖 17 类事件、1000+ 可复现情景。
- **[FARM](./paper-farm-failure-readout.md)** — 同样关心「出事」，但 FARM 是 **运行时失败读出**（部署期监控）；ReactHuman 是 **离线评测集**（选型期打分）。
- **[具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)** — 该指南按「任务域 → 物理接地度 → 指标可分解性」选基准；ReactHuman 落在 **高物理接地 + 多诊断指标** 一档，但开源边界为 **部分开源**（仅 HF 数据集）。
- **[仿真 vs 真机评测差距](../concepts/sim-vs-real-eval-gap.md)** — ReactHuman 的真值全部来自刚体仿真；引用其分数时需按该页口径打折看待真机外推。

- **读法：** 以上为知识库内 **路线级** 对照；与原文对照模型、任务集与逐项指标以 **原文 PDF** 为准（[参考来源](#参考来源)）。

## 结论

**ReactHuman 适合作为本期「部分开源」边界下的快速索引页，部署前请核对仓库/README 可运行性。**

1. 核心贡献：真正危险的反应要把每个动作执行出来测——突发家庭危险下的物理接地 MLLM 评测。
2. 开源结论：**部分开源** — 以项目页实际链接为准（入库日 2026-09-11）。
3. 横向对照见 [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)，避免与同 arXiv 重复造页。

## 工程实践

表 1 的被试模型来自对 306 个场景的评测；给定单次冻结观测，模型提交不可中途重规划的动作方案。

## 局限与风险

真值来自刚体仿真，不含破碎和形变；有动作物理回放不等于实机闭环测评。

## 关联页面

- [14 篇技术地图](../overview/dexterous-wm-humanoid-14-papers-technology-map.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)
- [Generative World Models](../methods/generative-world-models.md)
- [Manipulation](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页在该选型链路中的定位（高物理接地 / 多诊断指标 / 部分开源）
- [仿真 vs 真机评测差距](../concepts/sim-vs-real-eval-gap.md) — 仿真真值口径下引用分数的折扣读法

## 参考来源

- [原文核对摘要](../../sources/papers/inbound200-20261212-262-paper-reacthuman.md)：表 1 的被试模型来自对 306 个场景的评测；给定单次冻结观测，模型提交不可中途重规划的动作方案。真值来自刚体仿真，不含破碎和形变；有动作物理回放不等于实机闭环测评。

- [reacthuman_arxiv_2609_10895.md](../../sources/papers/reacthuman_arxiv_2609_10895.md)
- [wechat 14篇盘点](../../sources/blogs/wechat_embodied_station_14_papers_dexterous_wm_humanoid_2026-09-11.md)
- [arXiv:2609.10895](https://arxiv.org/abs/2609.10895)
- [arXiv PDF](https://arxiv.org/pdf/2609.10895)：已通读方法部分（实验与附录以略读为准）：§3.4 场景生成与真值、§4 指标体系、Fig. 2 流水线图注

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.10895)
- [项目页/资源](https://arxiv.org/abs/2609.10895)
