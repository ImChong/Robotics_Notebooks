---
type: entity
tags:
  - paper
  - dexterous-manipulation
  - grasping
  - vlm
  - flow-matching
  - pku
status: complete
updated: 2027-01-02
arxiv: "2609.18117"
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../concepts/contact-rich-manipulation.md
  - ./paper-fierce.md
  - ../overview/constraint-control-11-papers-technology-map.md
original:
  - ../../sources/papers/opendexgrasp_arxiv_2609_18117.md
sources:
  - ../../sources/papers/opendexgrasp_arxiv_2609_18117.md
  - ../../sources/sites/opendexgrasp.md
  - ../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md
summary: "OpenDexGrasp（arXiv:2609.18117）：自然语言功能意图 + 多视角 RGB + 点云几何 → 高 DoF 任务导向抓取；C2A 数据：1.24M 自动合成 + 27.42k 遥操作对齐；真机平均成功率 72.0%。"
authors:
  - "Jiyao Zhang"
  - "Junhan Wang"
  - "Tianyu Wang"
  - "Zeyuan Chen"
  - "Anthony Bolton"
  - "Yitong Peng"
  - "Hao Dong"
---

# OpenDexGrasp：开放词汇任务导向的灵巧抓取（arXiv:2609.18117）

**OpenDexGrasp**（*OpenDexGrasp: Open-vocabulary Task-Oriented Dexterous Grasping*，[arXiv:2609.18117](https://arxiv.org/abs/2609.18117)，[项目页](https://opendexgrasp.github.io/)）来自 [具身智能小站 11 篇盘点](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)（2026-09-20）。

> 署名核对（2027-01-02）：[arXiv:2609.18117v4 作者元数据](https://arxiv.org/abs/2609.18117v4)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**自然语言功能意图 + 多视角 RGB + 点云几何 → 高 DoF 任务导向抓取；C2A 数据：1.24M 自动合成 + 27.42k 遥操作对齐；真机平均成功率 72.0%。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 灵巧手自由度 |
| VLM | Vision-Language Model | 开放词汇语义编码 |
| C2A | Coverage-to-Alignment | 先扩覆盖再遥操作对齐的数据配方 |
| SR | Success Rate | 抓取/任务成功率 |

## 为什么重要

- 同一物体「拿稳」与「拿得能用」不同；开放词汇任务导向灵巧抓取需语义–几何–动作统一表示。
- [官方仓库](https://github.com/opendexgrasp/OpenDexGrasp) 根目录只见 README，标注待发布，未确认可运行实现、权重或数据下载。
- 与 [11 篇技术地图](../overview/constraint-control-11-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    subgraph DATA["OpenDexVerse 数据 (C2A Recipe)"]
        A["Omni6DPose 真实扫描物体"] --> B["OpenDex-Scale<br/>BoDex 式采样优化生成抓取 → 3 视角渲染 → VLM 判断功能并生成任务描述"]
        MAN["实物遥操作"] --> C["OpenDex-Align<br/>人类遥操作 + 类别级稠密对应迁移到相近实例"]
    end
    B -->|覆盖阶段: 预训练| T["OpenDexGrasp 训练<br/>L = L_act + 0.3 · L_aff"]
    C -->|对齐阶段: 继续训练| T
    subgraph INFER["推理"]
        D["多视角 RGB + 自由语言指令"] --> E["Qwen3-VL 编码器<br/>隐藏状态 H^ℓ"]
        F["物体点云"] --> G["层级点云编码器<br/>几何 token z_P"]
        H["高斯噪声 a_0"] --> I["Transformer flow-matching 动作专家<br/>自注意力融合 z_P / 查询 / 动作 token<br/>交叉注意力读取 H^ℓ"]
        E --> I
        G --> I
        I --> J["Euler 积分 K 步 → 灵巧抓取位姿<br/>p + 6D 旋转 + 关节"]
    end
    I -.训练时辅助监督.-> K["Affordance 头 (点级功能图)<br/>focal + dice 损失"]
    G -.-> K
```

图依据：论文 §4.1–4.2 / Fig. 2、§5.1–5.4 / Fig. 4

## 核心原理

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.18117](https://arxiv.org/abs/2609.18117) |
| **开源** | 未核实可运行实现 |
| **要点** | VLM 语义 token + 点云几何 → flow-matching action expert 直接生成功能抓取；affordance 作辅助监督非级联瓶颈。 |
| **文内指标** | Seen functional SR 68.07%；Unseen 62.96%；真机平均 72.0% vs DexGraspNet 2.0* 59.0%。 |

## 源码运行时序图

**不适用。** [官方仓库](https://github.com/opendexgrasp/OpenDexGrasp) 根目录只见 README，标注待发布，未确认可运行实现、权重或数据下载。


## 实验与评测

- §4、表 1：OpenDex-Scale 的 124 万为自动合成总数，约 55.72 万被标为功能性抓取；OpenDex-Align 的 2.742 万包括遥操作与同类实例迁移，不是 2.742 万条独立人工示范。
- §6.2、表 2：功能抓取仿真成功率为已见 68.07%、未见 62.96%；CLIP 增强且使用同一数据训练的 DexGraspNet 2.0⋆ 为 50.88%、43.22%。§6.3 各划分加权成功率 71.65%，移除功能部位监督后为 67.49%。
- §6.4、附录 C.4：Franka Panda 上装 Sharpa Wave Hand，D435 估计物体位姿；五个已见、五个未见物体各执行 10 个**人工事先排除桌面碰撞或遮挡后的**候选，抓取后另沿闭合方向加 0.05 rad；报告成功率 72/100 vs 对照 59/100。成功定义为抓起目标，不是完整完成对应工具任务。

## 对比

| 对照维度 | 本文方案（OpenDexGrasp） | 同数据 / 消融对照 | 论文实测差异（§6） |
|---|---|---|---|
| **仿真功能抓取（表 2）** | VLM 语义 + 点云几何 → Flow-Matching 动作专家（辅助 Affordance 监督） | CLIP 增强且同数据训练的 DexGraspNet 2.0⋆ | 已见 **68.07%** vs **50.88%**；未见 **62.96%** vs **43.22%** |
| **Affordance 辅助监督消融（§6.3）** | 联合训练 $\mathcal{L}_{act} + 0.3\mathcal{L}_{aff}$ | 移除功能部位辅助监督 | 各划分加权成功率 **71.65%** vs **67.49%** |
| **真机灵巧抓取（§6.4，10 物体 × 10 次）** | OpenDexGrasp（人工预排除碰撞/遮挡候选 + 0.05 rad 闭合） | DexGraspNet 2.0⋆ | **72/100 (72.0%)** vs **59/100 (59.0%)** |

## 结论

**Coverage-to-Alignment（C2A）数据配方配合 VLM–点云流匹配动作专家，可在高自由度灵巧手上显著提升开放词汇功能抓取成功率，但当前仍属开环抓取抬升而非闭环工具使用。**

- 先用 124 万自动合成（OpenDex-Scale，含约 55.72 万功能抓取）扩覆盖，再用 2.742 万遥操作与实例迁移（OpenDex-Align）对齐，在仿真与真机上均稳定超越 CLIP 增强的 DexGraspNet 2.0⋆。
- 将 Affordance 图作为训练期辅助损失而非推理期级联瓶颈，既能保留 4.16 个百分点的语义定位增益（71.65% vs 67.49%），又避免了二次优化误差放大。
- 真机评测（72/100）定义的是抓取抬升而非完成完整工具操作，且依赖候选预筛选、固定闭合修正与开环执行；官方仓库目前仅见 README 待发布。

## 工程实践

评估时分别记录候选采样总数、不可达候选剔除比例、通过筛选后的抓取抬升成功率和完整任务完成率。功能部位图用于训练监督，论文不要求部署端把它交给第二个优化器。

## 局限

推理开环，使用筛选和固定闭合修正，没有触觉或闭环恢复；真实评测排除了部分高碰撞或不稳定风险的物体/动作。语言视觉模型的部件识别错误可传递到抓取结果。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [vla](../methods/vla.md)
- [contact-rich-manipulation](../concepts/contact-rich-manipulation.md)
- [paper-fierce](./paper-fierce.md)

## 参考来源

- [opendexgrasp_arxiv_2609_18117.md](../../sources/papers/opendexgrasp_arxiv_2609_18117.md)
- [wechat_embodied_station_11_papers_constraint_control_2026-09-20.md](../../sources/blogs/wechat_embodied_station_11_papers_constraint_control_2026-09-20.md)
- [arXiv:2609.18117](https://arxiv.org/abs/2609.18117)
- [arXiv PDF v4](https://arxiv.org/pdf/2609.18117v4)：已核对全文 §1–8、图 1–5、表 1–4，附录 A–D（实现参数、OpenDexVerse 构建、评测口径与真机协议、直接抓取生成消融）。


## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.18117)
- [项目页](https://opendexgrasp.github.io/)

