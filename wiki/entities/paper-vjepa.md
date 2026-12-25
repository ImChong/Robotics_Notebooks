---
type: entity
project_id: v-jepa-v1
arxiv: "2404.08471"
venue: "arXiv 2024"
code: https://github.com/facebookresearch/jepa
tags: [paper, jepa, world-models, video-representation, self-supervised-learning, meta, inria, nyu]
status: complete
updated: 2026-12-25
summary: "V-JEPA 2024：VideoMix2M 约200万视频，高比例3D块遮挡，EMA 目标编码器和 L1 latent loss；冻结 attentive probe 在 SSv2 72.2%，不含动作条件机器人规划。"
related:
  - ./paper-lecun-autonomous-machine-intelligence.md
  - ./paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md
  - ./paper-vjepa2.md
  - ../methods/generative-world-models.md
  - ../concepts/visual-representation-for-policy.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/vjepa_arxiv_2404_08471.md
sources:
  - ../../sources/papers/vjepa_arxiv_2404_08471.md
  - ../../sources/repos/vjepa-v1.md
---

# V-JEPA：Revisiting Feature Prediction for Learning Visual Representations from Video

## 一句话定义

把 I-JEPA 的空间遮挡预测扩展到视频时空 patch，在不使用文本、预训练图像编码器、负例和像素重建的条件下学习可迁移视觉表征。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| V-JEPA | Video Joint-Embedding Predictive Architecture | 视频 latent 预测 |
| EMA | Exponential Moving Average | 动量教师更新 |
| ViT | Vision Transformer | 时空 token 编码 |
| SSv2 | Something-Something V2 | 细粒度动作分类基准 |

## 为什么重要

相较图像模型，视频训练能通过物体随时间变化和遮挡学习动态概念。[V-JEPA 2](./paper-vjepa2.md) 后续才增加动作条件预测器与机器人 MPC，不应混淆两篇论文。

## 核心原理

| 项 | 内容 |
|---|---|
| 作者 | Adrien Bardes 等 |
| 机构 | 元宇宙人工智能研究院（Meta FAIR）；法国国家信息与自动化研究所（Inria）；纽约大学（NYU）及法国高校 |
| 论文 | arXiv:2404.08471v1（2024） |
| 数据 | VideoMix2M 约200万视频，16帧，stride4 |
| 表征 | 2×16×16 tubelet，224分辨率8×14×14=1568 tokens |
| 目标 | latent L1；EMA + stop-gradient 防坍塌 |
| 开放 | 官方训练、探针和 checkpoints，CC BY-NC 4.0 |

长程与短程空间 mask 由2个70%大块、8个15%小块分别叠加而成，平均遮挡约90%，对应全时间轴。一次完整视频通过 target encoder，为同 clip 多个 mask 提供潜空间监督。online encoder 仅处理余下 tokens，predictor 利用目标位置输出 masked latent。该 mask 并非严格只预测未来帧（可同时看到目标之前之后的可见 token）。

```mermaid
flowchart LR
  Video["16 帧视频片段"] --> Tokens["时空 tubelet + 位置编码"]
  Tokens --> Mask["两类高比例3D块遮挡"]
  Tokens --> Target["完整 clip EMA 教师"]
  Mask --> Context["在线 encoder 可见 tokens"]
  Context --> Pred["目标位置条件 predictor"]
  Mask --> Pred
  Target --> Loss["目标 latent L1"]
  Pred --> Loss
  Loss --> Opt["在线参数梯度更新"]
  Opt --> Target
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as 研究者
  participant Entry as app.main
  participant Train as app/vjepa/train.py
  participant T as target_encoder
  participant E as encoder
  participant P as predictor
  U->>Entry: YAML 和设备参数
  Entry->>Train: 启动 video pretraining
  loop batch 和两类 mask
    Train->>T: 完整 clip no_grad
    T-->>Train: LayerNorm 后按 mask 取目标
    Train->>E: 可见 tubelet
    E->>P: context 与目标位置
    P-->>Train: 目标 latent
    Train->>Train: L1 + optimizer.step
    Train->>T: EMA
  end
```

标准 `configs/pretrain/vith16.yaml` 的 loss_exp=1.0、reg_coeff=0.0。实现虽支持方差 regularizer，但此配置不计入。以上为源码静态核查。

## 实验与评测

最大 H/16 384 的冻结 attentive probe 多clip评测 K400 81.9%、SSv2 72.2%、IN1K 单层77.4%（两层探针77.9%）。监督标签减少时 SSv2（5/10/50%标签）54.0/59.3/67.9；并不等于无标签下游分类。训练90k iterations、224模型 batch3072、384模型 batch2400；masked 视频表示的扩散可视化是后训练的解码器，非本文算法输出。

## 与其他工作对比

I-JEPA 为静态空间预测；V-JEPA 引入时空 tubelet、多 mask 和视频 probe。VideoMAE 使用像素重建监督，而本标准配置预测 L1 特征；V-JEPA 2-AC 后续引入显式动作与机器人规划。

## 结论

- 特别适合比较静态表征与运动表征的质量；不能直接替代机器人 policy。
- 公开标准配置采用单一 latent L1，并保留 EMA 教师。
- 对比需固定冻结/微调方式、探针、clip 个数、分辨率与标签预算。

## 工程实践

本地例程 `python -m app.main --fname configs/pretrain/vitl16.yaml --devices cuda:0`，评测 `python -m evals.main --fname ...`；数据路径需要自行改为实际视频集合。单卡入口仅用于调试，与论文大规模训练不同。

## 局限与风险

没有动作条件或者机器人闭环验证；时空补全不自动保证物理可控性。论文结果作者报告，未独立复现；源码非商用许可。

## 关联页面

- [2022 JEPA 提案](./paper-lecun-autonomous-machine-intelligence.md)
- [I-JEPA](./paper-sa-2301-08243-i-jepa-self-supervised-learning-from-images-with.md)
- [V-JEPA 2/2-AC](./paper-vjepa2.md)
- [视觉表征](../concepts/visual-representation-for-policy.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [操作任务](../tasks/manipulation.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [原论文与核查记录](../../sources/papers/vjepa_arxiv_2404_08471.md)
- [官方仓与配置](../../sources/repos/vjepa-v1.md)

## 推荐继续阅读

- [arXiv](https://arxiv.org/abs/2404.08471)
- [官方 GitHub](https://github.com/facebookresearch/jepa)
