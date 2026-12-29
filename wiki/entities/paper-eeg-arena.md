---
type: entity
project_id: eeg-arena
arxiv: "2609.32743"
project: https://eeg.fm/benchmarks/
code: https://github.com/OrangeP0P/eeg-arena
tags: [paper, polyu, eeg, bci, benchmark, foundation-model]
status: complete
updated: 2026-12-29
summary: "EEG-Arena 比较30个脑电FM变体与25监督基线、23数据集57任务，五协议超2万次评测；控制结构的600→30,000h数据缩放增益显著，跨家族参数量与性能无一致正关系。"
original:
  - ../../sources/papers/eeg-arena-arxiv-2609-32743.md
sources:
  - ../../sources/papers/eeg-arena-arxiv-2609-32743.md
  - ../../sources/repos/eeg-arena.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-learning-data-pipelines.md
  - ./paper-omnieeg-bench.md
  - ./paper-mind-eeg.md
---

# EEG-Arena：2 万次 EEG 基础模型评测与缩放分析

## 一句话定义

将脑电模型、监督基线和多任务协议放到统一软件接口里，再用同结构随机训练、固定架构数据缩放和通道子集测试拆分不同因素。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EEG | Electroencephalography | 头皮电记录 |
| FM | Foundation Model | 基础模型 |
| WS | Within-Subject | 同受试者内部划分 |
| CS | Cross-Subject | 受试者互斥划分 |
| BA | Balanced Accuracy | 类别召回率平均 |
| CKA | Centered Kernel Alignment | 表征相似度 |
| LOSO | Leave-One-Subject-Out | 单受试者留出 |

## 为什么重要

机构：香港理工大学（PolyU）、利物浦大学、西交利物浦大学。机器人学习与脑信号任务都需要区分架构、数据、监督量和部署设备差异，不宜将不同预训练资源的模型绝对排名解释为规模定律。

## 核心原理与流程总览

```mermaid
flowchart TD
  A["23 数据集与任务定义"] --> B["HDF5 缓存和数据划分"]
  B --> C["30 FM 变体与25监督基线"]
  C --> D["I 总体评测"]
  C --> E["II 全微调与随机初始化"]
  C --> F["III 模型规模观察"]
  B --> G["IV 固定结构数据规模"]
  B --> H["V 通道子集与兼容性"]
  D --> J["任务指标与多维选型"]
  E --> J
  F --> J
  G --> J
  H --> J
```

支持同人、跨人、LOSO，10–20/10–10/10–5/动态电极选择，兼容不同模型-specific 处理。直接预训练数据重叠与不支持组合排出排名，固定 train/val/test，选最佳验证 checkpoint 后测试。57任务七范式（运动想象、睡眠、认知负荷、临床、听觉注意、ERP、情绪）。30是含多家族变体数量，25监督基线包括24 DL和1传统；>20,000是作者评估总数非受试者数。

## 实验评测与对比

| 协议 | 设置与结论 |
|---|---|
| I 总体 | BA/macro-F1/κ 的任务内 rank 均值再排名，双极/非双极分榜；非双极 REVE-base、ST-EEGFormer-small、LEAD、HEAR-large占优；双极 BIOT 等强，Top-5计数受有效任务数影响。 |
| II 预训练 | 十模型同架构 Full-FT 与 Scratch-ST 在 2/5/10/25/50/100% 训练标签预算；8/10首epoch正增益，最终均值0.4→8.2百分点，≥25%时十模型均正增益。 |
| III 参数量 | 跨模型与家族变体观察，无一致正关系；REVE-base 可超过 large。非因果控制。 |
| IV 数据量 | REVE-base固定结构、目标及优化器，600/1500/3000/7500/15000/30000h；600→30000h 的 WS/CS 全微调提升6.69/4.22百分点。 |
| V 电极 | 六受限模型与四灵活模型比较任务先验通道子集，灵活模型绝对性能普遍更高；不是随机坏道测试或保证相对退化更小。 |

数据规模实验还比较微调前后参数相对 L2 位移与 1−CKA 表征变化：更大预训练集对应较小参数位移而更大输出表征变化，15k–30k小时中间层适配更明显，早期层基本稳定；不能推出任意架构/数据配比均该趋势。

## 与其他工作的对比

[OmniEEG-Bench](./paper-omnieeg-bench.md) 的跨模型参数相关并非控制因果，且冻结 LP 与全微调榜不同；[MIND-EEG](./paper-mind-eeg.md) 在同家族和数据规模变化中验证正向增益，证据更接近受控规模实验。数据规模仍有数据组成/预算约束。

## 结论

预训练收益、结构、通道兼容性和成本需要分开评价。论文给八维归一化应用权重，不提供对所有 BCI 应用唯一最优模型。

- 比较架构匹配 scratch 和预训练微调，避免把算法配置效果当预训练收益。
- 分开 bipolar / non-bipolar，记录有效任务集合。
- 衡量通道缺失及预训练与目标数据重叠；同人不等于跨人泛化。
- 用实际实时系统验证延迟、拒识、安全和成功率，不用离线脑电分类替代。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as run_single_experiment.py
  participant R as Model registry
  participant D as Finetune adapter
  participant T as Trainer
  participant E as ExperimentTracker
  U->>R: get_model_config 与 resolve_weight_path
  U->>D: get_finetune_adapter 和 get_data_loader
  U->>R: 构建模型
  U->>T: Trainer.train
  T->>T: 训练并选择最佳验证状态
  T->>T: 恢复最佳状态后 test
  T->>E: 最终指标和实验记录
```

## 工程实践

代码固定 b2ea1f64，MIT；单任务通过 run_single_experiment.py --model --dataset --task，批实验 run_batch_experiments.py 读取 JSON 与 GPU 列表。数据需从 ModelScope 已标准化可再分发部分缓存或原始数据构建（完整评测缓存至少3TB），各上游权重和数据许可独立；当前发布已增加 MIND/UBM 等不等同论文v1固定规模，榜单是动态资源。未下载数据、执行实验或训练。

## 局限与风险

跨家族参数规模观察存在混杂；仅 REVE-base 数据规模受控；通道减少按任务先验而非硬件失效随机坏道。未证明临床/真实机器人闭环或特定边缘计算平台可部署。

## 关联页面

- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [OmniEEG-Bench](./paper-omnieeg-bench.md)
- [MIND-EEG](./paper-mind-eeg.md)

## 参考来源

- [91页正文与附录核查](../../sources/papers/eeg-arena-arxiv-2609-32743.md)
- [官方项目、源码和数据入口核查](../../sources/repos/eeg-arena.md)

## 推荐继续阅读

- [论文](https://arxiv.org/pdf/2609.32743v1) · [官方动态榜单](https://eeg.fm/leaderboards/)
