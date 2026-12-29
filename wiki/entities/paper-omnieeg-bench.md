---
type: entity
project_id: omnieeg-bench
arxiv: "2606.00815"
code: https://github.com/ncclab-sustech/omni-eegbench
status: complete
updated: 2026-12-29
tags: [paper, sustech, eeg, bci, benchmark, foundation-model]
summary: "统一54个EEG数据集58项任务，比较10个基础模型在跨人/跨trial、少样本和通道置零下的解码表现；冻结与全微调榜单不同，跨模型相关不等于因果缩放。"
original:
  - ../../sources/papers/omnieeg-bench-arxiv-2606-00815.md
sources:
  - ../../sources/papers/omnieeg-bench-arxiv-2606-00815.md
  - ../../sources/repos/omni-eegbench.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-learning-data-pipelines.md
  - ./paper-eeg-arena.md
  - ./paper-mind-eeg.md
---

# OmniEEG-Bench：标准化 EEG 基础模型评测

## 一句话定义

把异构 EEG 数据整理为统一任务卡，并按受试者、试验、标签预算和通道缺失条件比较迁移表示，而不是只记录训练集分类准确率。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EEG | Electroencephalography | 脑电信号 |
| BCI | Brain–Computer Interface | 脑机接口 |
| FM | Foundation Model | 基础模型 |
| LP | Linear Probing | 冻结编码器只训练分类头 |
| FFT | Full Fine-Tuning | 全参数微调 |
| SSVEP | Steady-State Visual Evoked Potential | 稳态视觉诱发电位 |
| ErrP | Error-Related Potential | 错误相关电位 |

## 为什么重要

机构：南方科技大学（SUSTech）、香港中文大学（深圳）、Omni-Intelligence、深圳 Loop Area Institute。BCI 的泛化难点不是普通 IID 图像分类：跨人、跨设备、任务窗长和电极位置均变化。对机器人的启发是按人/会话划分训练和验证，并在真实控制之前先量化意图解码的适用边界。

## 核心原理与流程总览

```mermaid
flowchart LR
  A["54 EEG 数据集"] --> B["统一任务卡与预处理"]
  B --> C["数据窗与受试者或 trial 分割"]
  C --> D["10 个基础模型适配输入和编码"]
  D --> E["冻结线性头或全参数微调"]
  D --> F["验证集最近邻或通道置零"]
  E --> G["按任务均衡准确率与名次"]
  F --> G
```

| 能力类别 | 任务示例 |
|---|---|
| 信号可靠性 | 去噪标签、重测稳定性 |
| 生物特征和疾病 | 年龄分组、癫痫异常、临床分类 |
| 意识与状态 | 睡眠、清醒/镇静、任务状态 |
| 认知和情绪 | 警觉性、负荷、情绪 |
| 自然刺激解码 | 语音注意、普通话声调、图像语义 |
| 运动与交互 | MI、SSVEP、ErrP、外骨骼 walk/stop |

论文 58 分类任务来自54个数据集，通用0.1–75 Hz带通与按来源50/60 Hz陷波，按模型200/250/256Hz重采样；1–30s非重叠任务窗。跨人和跨 trial 的 train/val/test 比例8:1:1；主榜优先跨人，Longitudinal test-retest 用 pooled multi-subject 特例。LP 低成本按受试者每类最多40样本，CS/WS各3种子；少样本2/5/10/30%、通道置零20/40/60/80%，各5种子。所谓 zero-shot 不训练任务头，但用有标签 validation gallery 做余弦最近邻，不是完全无标签。

## 实验评测与对比

- Cross-subject 优先 LP 主榜 BrainOmni、CBraMod、REVE 前三；multi-subject LP CBraMod、REVE、BrainOmni 平均 rank 2.76/3.25/4.36。主文 §4.1 对 FFT 列 CBraMod、LaBraM、FEMBA 平均 rank 4.51/4.88/5.42，附录 E 的前三改写为 LaBraM、NeuroLM、FEMBA，原文口径不一致，不视作确定单一排名。
- 全微调中7个基础模型超过 EEGConformer、9个超过 EEGNet；冻结 LP 中仅5个超过 EEGConformer。重度通道置零60–80%多数接近随机；自然刺激任务普遍难。表5外骨骼走/停二分类的最佳 LP 为0.523；未测试在线闭环运动成功率。
- 图7逐任务 Spearman rank 中位数：预训练数据集数量 −0.27（Wilcoxon p=1.1×10⁻⁷）、对数参数量 −0.21、发表年 −0.40；时长 −0.08、受试者数 −0.10。rank 越低越好，观察式关联不证明增加参数本身造成收益。PT 数据重叠和不兼容项排除，模型可测任务仍不同；连续 SEED-VIG 回归多数 R²接近零/负。

## 与其他工作的对比

[EEG-Arena](./paper-eeg-arena.md) 比较更多强监督基线，并做同架构 scratch 对照及固定结构数据缩放；[MIND-EEG](./paper-mind-eeg.md) 才有同家族容量变化实验。三个结论不应互相替换。

## 结论

统一协议有助于诊断模型能力，但公开分类榜单不是 BCI 产品安全、控制带宽或机器人级验收。

- 评估预训练泛化首选受试者隔离并披露数据重叠。
- 同时测冻结 LP 和完整 FFT，避免单一冻结分数作模型能力结论。
- “zero-shot” 仍依赖 validation gallery 标签，需明确数据预算。
- 通道置零不是自然设备漂移，且任务适配和实时安全须另测。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant M as main.py
  participant S as zarr_split 或 HDF5 indices
  participant D as Dataset 与 Loader
  participant F as models.factory
  participant E as engine
  M->>S: 生成固定 seed 的 split manifest
  M->>D: _build_loaders
  M->>F: get_model 与 setup_training_mode
  M->>E: train_one_epoch 或 evaluate_embed_nn
  E-->>M: validation 和 test metrics
  M->>M: 写 summary.json 并重建榜单
```

固定源码 9c6a9196，实际 zero-shot 分支 test 与 val gallery 比较；纸面 HDF5 之外当前配置可走 Zarr。

## 工程实践

`python main.py configs/linear_downsample_cross.yaml`；固定版本的默认路径需改成本地数据、10个上游模型 checkpoint、Zarr/Parquet或 HDF5 index；当前 cross config 的 Zarr 模式只 downsample train，按 subject_label 40，种子42/10/5。根目录无明确 LICENSE；仅公开 benchmark 实现，不声称完整数据与权重已打包。未运行模型训练与数据评估。

## 局限与风险

没有全量临床人群和采集设备覆盖，未纳入 PEFT，真实噪声与设备电极缺失复杂于置零。脑电的分类分数无法证明临床诊断、通用思想解码或外骨骼在线安全。

## 关联页面

- [AI 基准](../methods/ai-benchmark-evaluation.md)
- [机器人数据管线](../methods/robot-learning-data-pipelines.md)
- [EEG-Arena](./paper-eeg-arena.md)
- [MIND-EEG](./paper-mind-eeg.md)

## 参考来源

- [论文全文与附录核查](../../sources/papers/omnieeg-bench-arxiv-2606-00815.md)
- [官方源码核查](../../sources/repos/omni-eegbench.md)

## 推荐继续阅读

- [arXiv 原文](https://arxiv.org/pdf/2606.00815v1)
- [固定官方代码](https://github.com/ncclab-sustech/omni-eegbench/tree/9c6a9196087d877aa1f3fef9327d111c9146615c)
