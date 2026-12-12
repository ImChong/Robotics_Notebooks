---
type: entity
project_id: universal-brain-model
tags: [paper, meta, multimodal, neuroscience]
status: complete
updated: 2026-12-12
project: https://aidemos.atmeta.com/universal-brain/
code: https://github.com/facebookresearch/universal-brain
original:
  - ../../sources/papers/universal-brain-model.md
sources:
  - ../../sources/papers/universal-brain-model.md
  - ../../sources/repos/universal-brain-model.md
  - ../../sources/sites/universal-brain-model.md
related:
  - ../methods/unified-multimodal-tokens.md
  - ../methods/ai-benchmark-evaluation.md
summary: "五种人脑记录各自分块编码，交给同一个 Transformer 学表征，再按研究任务适配读出；不是通用读心或临床诊断工具。"
---

# Universal Brain Model：五类人脑记录的共享表征模型 / Universal Brain Model: a unified architecture to scale with human brain activity

## 一句话定义

为 EEG、MEG、iEEG、fMRI 和 fNIRS 分别设计输入层，预训练一个共享 Transformer，给不同研究任务输出可适配的脑信号表征。

## 英文缩写速查

| 缩写 | 英文全称 | 测量或用途 |
|---|---|---|
| EEG | Electroencephalography | 头皮电活动 |
| MEG | Magnetoencephalography | 脑活动产生的微弱磁场 |
| iEEG | Intracranial Electroencephalography | 颅内电极记录的电活动 |
| fMRI | Functional Magnetic Resonance Imaging | 基于磁共振测量血氧变化 |
| fNIRS | Functional Near-Infrared Spectroscopy | 以近红外光测量血氧相关变化 |
| MAE | Masked Autoencoder | 通过预测被遮住的输入学习表征 |

## 为什么重要

机构：Meta FAIR Brain & AI 团队与合作者；作者包括 Hubert Banville、Stéphane d’Ascoli、Simon Dahan、Julien Gadonneix、Bruno Aristimunha（共同贡献）及 Jean-Rémi King 等。

五类记录的空间、时间和信号含义不同。这里共享的是表示接口和编码器，不要求五种设备同期采集，也不把它们重采样成同一种脑信号。对机器人的借鉴是**保留各传感器前端，再在同一表征空间建模**；论文未评估机器人控制。

## 核心机制

1. 先按设备预处理，按空间单元和时间切块。EEG、MEG 与 iEEG 采用 0.5 秒块；fMRI 与 fNIRS 为 2 秒块。前者用卷积投影，后者用线性投影，再加入时间、位置和设备信息。
2. 预训练随机遮盖每窗 75% 的脑 token。共享编码器读可见部分；解码器按设备预测被遮的离散码或连续信号。
3. 有受试者所见、所听或所读的刺激记录时，冻结的外部编码器生成刺激特征作为监督目标。刺激特征在训练输入中始终遮盖，且不需要作为下游编码输入。

```mermaid
flowchart TD
    A["单一设备的脑记录"] --> B["设备专用处理和时空分块"]
    B --> C["预训练随机遮盖脑信号"]
    C --> D["共享 Transformer 编码可见 token"]
    D --> E["预测被遮信号；有配对时另预测刺激特征"]
    D --> F["下游：读取脑 token 并适配任务头"]
```

## 评测与证据

- 论文预训练语料为 **113.1k 小时、526 项公开研究**，表 S6 的 38.1k 为逐研究计数，不能当作全量去重人数。
- NeuralBench 包含 **74 项不同任务、132 个任务 × 设备组合**，对比 60 个模型。论文 large 版在全量微调协议下五个设备分榜的综合分均第一，73% 的任务 × 设备组合进入前三。综合分以无信息基线及完美预测归一化，再按任务类别平均；不是准确率，也不能跨设备横比。
- 部分任务的同源数据出现在预训练语料中，作者按协议保留测试数据；不能把全榜当作从研究来源到受试者均全新。临床类别除 fNIRS 外并非各项领先。

## 与其他工作的对比

- **对比单模态或重采样统一输入的脑模型**：保留五类脑信号（EEG、MEG、iEEG、fMRI、fNIRS）各自的空间、时间与设备专用前端分块投影，再交由共享 Transformer 编码器建模，不强制同期采集或重采样为同构信号。
- **对比 NeuralBench 60 个基线模型**：论文 `large` 版在全量微调协议下五个设备分榜综合分均居首位，并在 **73%** 的任务 × 设备组合中进入前三（但在临床类别除 fNIRS 外并非各项领先）。

## 结论

保留传感器专用输入前端并共享主干编码器的掩码预训练范式，能够在异构人脑记录模态间实现有效迁移，但仍受限于预训练语料分布与下游任务边界。

- 对机器人多传感器建模的启发在于「前端分设备时空编码 + 共享表征空间」，而非强行对齐采样率。
- 使用公开 Hugging Face 权重（`xtiny` 至 `base` v0.1，CC BY-NC 4.0）时，需注意其并非论文主榜 `large` 检查点，且须分别核对代码 MIT 与上游数据许可。
- 仅限受控研究任务表征分析，不可用于临床诊断、监测或个体意图还原。

## 源码运行时序图

固定版本 [`8bb91c7df`](https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed)。依据 [`processor.py`](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/processor.py#L38-L117) 和 [`checkpoints.py`](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/checkpoints.py#L112-L137) 静态追踪公开推理接口，未运行或下载模型权重。

```mermaid
sequenceDiagram
    participant U as 研究脚本
    participant P as 预处理器
    participant E as 公开编码器
    U->>P: 选择型号、设备及版本并加载配置
    U->>P: 提供记录和时间窗口
    P-->>U: 输入张量及适用的通道位置
    U->>E: 加载同型号同设备检查点并传入张量
    E-->>U: 每个脑信号时空块的嵌入
```

## 工程实践

- 公开代码为 MIT；Hugging Face 上的 xtiny、tiny、small、base v0.1 权重是 **CC BY-NC 4.0**，基于可公开发布的研究子集重新训练，不是论文主榜 large 版检查点。代码许可与模型、上游数据许可须分别核对。
- API 返回每个时空块的 token，不直接返回诊断或完整文本。输入格式、时间窗与空间坐标按设备匹配，比较下游结果时同时固定权重版本、读出方式、数据拆分与评分规则。

## 局限与风险

这里的刺激特征重建和候选检索来自受控研究任务，不能推成对任意思想的还原。公开研究数据的分布、规模和潜在采集捷径会影响结论。作者不建议用于临床诊断、监测或个体判断；本条目不作此类用途建议。

## 关联页面

- [统一多模态 Token](../methods/unified-multimodal-tokens.md)：区分设备专用输入和共享编码器。
- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：对照评测拆分、基线归一化与分组聚合。

## 参考来源

- [一手论文归档](../../sources/papers/universal-brain-model.md) · [固定版源码核查](../../sources/repos/universal-brain-model.md) · [项目页与权重入口](../../sources/sites/universal-brain-model.md)

## 推荐继续阅读

- [Meta FAIR 原始技术报告](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf) · [NeuralBench 文档](https://facebookresearch.github.io/neuroai/stable/neuralbench) · [Base 权重卡](https://huggingface.co/facebook/universal-brain-base)
