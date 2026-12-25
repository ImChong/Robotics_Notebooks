---
type: entity
project_id: i-jepa
arxiv: "2301.08243"
venue: "CVPR 2023"
code: https://github.com/facebookresearch/ijepa
tags: [paper, jepa, world-models, self-supervised-learning, meta, mcgill, mila, nyu, awesome-world-models]
status: complete
updated: 2026-12-25
summary: "I-JEPA 用完整图像的 EMA 教师产生目标块表示，在线 encoder 仅见 context；预测 latent 而非像素，冻结视觉表征线性探针强，在静态图像上验证。"
related:
  - ./paper-lecun-autonomous-machine-intelligence.md
  - ./paper-vjepa.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../concepts/visual-representation-for-policy.md
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/ijepa_arxiv_2301_08243_full_reading_20261225.md
sources:
  - ../../sources/papers/ijepa_arxiv_2301_08243_full_reading_20261225.md
  - ../../sources/repos/ijepa.md
  - ../../sources/papers/sun_awesome_wm_2301_08243_i-jepa-self-supervised-learning-from-ima.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture

## 一句话定义

以单张部分可见图像为 context，预测同一图像其他区域在 EMA target encoder 中的语义特征；不需像素重构或人工设计的多视图不变性目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| I-JEPA | Image Joint-Embedding Predictive Architecture | 图像潜表示预测 |
| ViT | Vision Transformer | 图像 patch 编码器 |
| EMA | Exponential Moving Average | 动量教师 |
| SSL | Self-Supervised Learning | 自监督表示学习 |

## 为什么重要

从 [LeCun 提案](./paper-lecun-autonomous-machine-intelligence.md) 落到可训练实例：把目标遮挡区域的表征而非像素作为监督。机器人视觉编码可复用这种语义特征，但静态图像训练不包含动作条件转移。

## 核心原理

| 项 | 内容 |
|---|---|
| 作者 | Mahmoud Assran 等 |
| 机构 | 元宇宙人工智能研究院（Meta FAIR）；麦吉尔大学（McGill）；Mila；纽约大学（NYU） |
| 论文 | CVPR 2023，arXiv:2301.08243v3 |
| 输入 | 同一静态图像，目标及可见 context patch |
| 输出 | 缺失区域 patch latent；无机器人动作 |
| 代码及权重 | 官方仓提供训练和 checkpoint，CC BY-NC 4.0 |

四个可能重叠的目标块（面积0.15–0.20），context 最初覆盖0.85–1.0面积，并剔除所有目标块重叠。教师先看完整图像，再选择目标位置的特征，避免用局部、缺乏上下文的教师 patch 表示作监督。预测位置 token 明确目标位置，动量教师不走反传。论文以 L2 形式描述，公开源码实际采用 Smooth L1。

```mermaid
flowchart LR
  Img["单张图像"] --> Full["完整图像输入 EMA 教师"]
  Img --> Mask["采样目标块 / 可见 context"]
  Mask --> Online["在线 ViT 仅见 context"]
  Full --> Target["按目标块取出教师 latent"]
  Online --> Pred["预测器 + 目标位置 token"]
  Mask --> Pred
  Pred --> Loss["latent 预测损失"]
  Target --> Loss
  Loss --> Update["更新在线 encoder / predictor"]
  Update --> Full
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as 研究者
  participant Entry as main.py
  participant Train as src/train.py
  participant Mask as multiblock
  participant Teacher as target_encoder
  participant E as encoder
  participant Pred as predictor
  U->>Entry: 配置和设备参数
  Entry->>Train: 启动训练
  loop 每个 batch
    Train->>Mask: 采样 context 与目标 indices
    Train->>Teacher: 完整图像编码 no_grad
    Teacher-->>Train: LayerNorm 后选择目标特征
    Train->>E: context tokens
    E->>Pred: context 特征及 mask 位置
    Pred-->>Train: 预测目标 latent
    Train->>Train: Smooth L1 / optimizer.step
    Train->>Teacher: EMA 参数更新
  end
```

## 实验与评测

IN1K 线性探针（冻结 encoder，训练监督线性头）ViT-H/14 224分辨率 300 epochs 为79.3%，ViT-H/16 448为81.1%；仅1%标签适配后 H/16 448为77.3%。H/14 在16张 A100上预训练不到72小时。Appendix A 无 CLS，使用 patch 平均池化；Appendix C 的目标块和 context 消融说明两个方向都需适度。扩散解码可视化是预训练后单独训练，不是原始 JEPA 像素输出。

## 与其他工作对比

相对 MAE 的像素重建，I-JEPA 使用可训练目标 encoder 选择潜空间监督；相对 DINO/iBOT 的增强视图相似与混合目标，它的一次图像 context 预测不依赖该类不变性目标。V-JEPA 加入时序 token，尚未引入动作。

## 结论

- 从完整教师语义表征构造监督，目标块不是从 teacher 输入中遮挡掉。
- 避免将论文 L2 写成源码精确复现；原始仓用 Smooth L1。
- 线性探针验证的是视觉表征迁移能力，不是闭环控制、MPC 或真机成功率。

## 工程实践

官方入口 `python main.py --fname configs/in1k_vith14_ep300.yaml --devices cuda:0`；该设备示例不能复现原训练算力预算。先固定 checkpoint、分辨率、patch、池化及下游标签数量再比较 encoder。源码和配置已静态核对，未重训。

## 局限与风险

静态图像缺失区域预测，无法直接推断动作后果；可视化补全可能是合理假设，不是测量。仓库许可为非商用 CC BY-NC 4.0；不能把后续 V-JEPA 2 的 MIT 许可倒推到此仓。

## 关联页面

- [LeCun JEPA 奠基](./paper-lecun-autonomous-machine-intelligence.md)
- [V-JEPA 视频扩展](./paper-vjepa.md)
- [视觉表征](../concepts/visual-representation-for-policy.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [模型式强化学习](../methods/model-based-rl.md)
- [Awesome World Models](../entities/awesome-world-models.md)
- [该索引技术地图](../overview/sun-awesome-wm-technology-map.md)
- [操作任务](../tasks/manipulation.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [作者原文全文核查](../../sources/papers/ijepa_arxiv_2301_08243_full_reading_20261225.md)
- [官方实现核查](../../sources/repos/ijepa.md)
- [历史策展索引条目](../../sources/papers/sun_awesome_wm_2301_08243_i-jepa-self-supervised-learning-from-ima.md)（继续保留索引映射，非本次证据来源）

## 推荐继续阅读

- [CVPR 论文原文](https://arxiv.org/abs/2301.08243)
- [官方 GitHub](https://github.com/facebookresearch/ijepa)
