---
type: entity
project_id: v-jepa-2-1
arxiv: "2603.14482"
venue: "arXiv 2026"
code: https://github.com/facebookresearch/vjepa2
code_scope: "app/vjepa_2_1, configs/train_2_1"
project_distinction: "V-JEPA 2.1 为独立 2603.14482 论文；共享 vjepa2 仓而非原版 2506.09985 预训练配方。"
tags: [paper, jepa, world-models, visual-representation, meta, awesome-world-models]
status: complete
updated: 2026-12-25
summary: "V-JEPA 2.1 以 visible 与 masked 的 dense loss、多层监督、模态独立 tokenizer 强化稠密视觉特征；相同 Franka CEM 抓取60→70%，导航专用 CDiT 开环10.6秒。"
related:
  - ./paper-vjepa.md
  - ./paper-vjepa2.md
  - ./paper-lewm.md
  - ../methods/generative-world-models.md
  - ../concepts/visual-representation-for-policy.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
original:
  - ../../sources/papers/vjepa21_arxiv_2603_14482_full_reading_20261225.md
sources:
  - ../../sources/papers/vjepa21_arxiv_2603_14482_full_reading_20261225.md
  - ../../sources/repos/vjepa2.md
  - ../../sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# V-JEPA 2.1：Unlocking Dense Features in Video Self-Supervised Learning

## 一句话定义

在原版 V-JEPA 2 的掩码表示预测之上，同时监督可见 patch，并把监督下沉到编码器多层中间表征，解决稠密空间几何与时间一致性不足的问题。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint-Embedding Predictive Architecture | 潜表示预测 |
| EMA | Exponential Moving Average | 动量教师 |
| CEM | Cross-Entropy Method | 候选动作规划优化 |
| CDiT | Conditional Diffusion Transformer | 导航专用潜空间预测器 |
| ATE | Absolute Trajectory Error | 轨迹误差 |

## 为什么重要

机器人操作和导航要求保留局部几何，不能只看视频动作分类。2.1 的核心是增强表征密集质量，和 [V-JEPA 2/2-AC](./paper-vjepa2.md) 的原版分阶段机器人规划是不同研究问题。

## 核心原理

| 项 | 内容 |
|---|---|
| 作者 | Lorenzo Mur-Labadia 等 |
| 机构 | 元宇宙人工智能研究院（Meta FAIR）；萨拉戈萨大学 |
| 论文 | arXiv:2603.14482v3 |
| 数据 | VisionMix163M（LVD142M 图像与大规模视频） |
| 预训练模型 | ViT-g 1B，ViT-G 2B；蒸馏 ViT-B 80M / L 300M |
| 开放 | 共享官方仓 MIT，2.1 特定模块 app/vjepa_2_1 |

- dense loss：masked 与 visible token 同时预测；context loss 权重依据距最近 mask 的时空距离逆平方根，并逐步 warm-up，降低复制可见 token 的捷径。
- 深层监督：编码器3个中间层与最后层特征经轻量融合送入 predictor，输出4个层级的预测并分别监督。
- 图像与视频 tokenizer 分开，对图像不再重复为静态视频；数据规模和高分辨率 cooldown 增强密集特征。
- 蒸馏与预训练分开：冻结 ViT-G teacher，学生为 B/L，损失只在最终层；学生 EMA 不用于该损失本身。

```mermaid
flowchart LR
  Input["图像或视频"] --> Token["各模态 tokenizer"]
  Token --> Mask["目标 / context 分区"]
  Token --> Target["EMA 教师多层特征"]
  Mask --> Enc["在线 encoder 多层融合"]
  Enc --> Pred["predictor 双输出"]
  Pred --> MP["masked latent loss"]
  Pred --> CP["visible context loss"]
  Target --> MP
  Target --> CP
  Mask --> CP
  MP --> Opt["在线参数优化"]
  CP --> Opt
  Opt --> Target
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as 研究者
  participant Entry as app.main
  participant Train as app/vjepa_2_1/train.py
  participant Teacher as target_encoder
  participant Encoder as encoder
  participant P as predictor
  U->>Entry: configs/train_2_1 下 YAML
  Entry->>Train: app vjepa_2_1
  loop 训练 batch
    Train->>Teacher: no_grad 多层目标 feature
    Teacher-->>Train: 分层 LayerNorm
    Train->>Encoder: 可见 token 与 modality
    Encoder->>P: 多层 feature + masks
    P-->>Train: z_pred 和 z_context
    Train->>Train: masked loss / context distance 权重
    Train->>Train: optimizer.step
    Train->>Teacher: EMA update
  end
```

实际配置 `configs/train_2_1/vitb16/pretrain-256px-16f.yaml` 的 app 字段为 vjepa_2_1；以上仅覆盖源码预训练交互，不是全部论文机器人或导航代码。公开 B/L 权重为蒸馏产物，不宜把预训练 YAML 当作对应 checkpoint 的精确历史训练复现。

## 实验与评测

单独加 context loss 会改善 ADE20K mIoU（22.2→33.9），同时损害 SSv2（72.8→62.5）；多层监督回补全局识别。Table6 相同 A100、CEM 800候选×10轮、H=1、3秒的 Franka 抓杯为60%→70%，到达/拿放相同100/80%。改变 H=8、300候选×15轮后抓取80%，但时间14秒。每技能10任务，差值为百分点，不是大规模真实任务泛化结论。

Table7 导航是在专门训练的 CDiT above latent 上，以3DoF、480候选、2秒4FPS轨迹、8步 DDIM 选择目标相似的路径：NWM103.2秒 vs ViT-g 10.6秒；平均归一化 ATE 3.032→2.975、RTE0.696→0.690。为开环规划时间和轨迹误差，不能解释成真机导航成功率或电机频率。

## 与其他工作对比

V-JEPA 2 主要对 masked tokens 预测；2.1 同时监督 context 并施加多层监督，通过模态 tokenizer 与数据规模提升局部空间特征。在导航任务中它与像素/SD-VAE-based NWM 的差异还包括使用8步 DDIM，因此应按实际规划预算对比。

## 结论

- 2.1 既监督 masked 目标也监督 visible token；平衡两种目标才有密集与全局视觉表现。
- 真实抓取增益需区分相同搜索设置与改变规划时域后的结果。
- 视觉 checkpoint 不包含通用机器人控制器，专门 action-conditioned / navigation predictor 与规划器必须另外准备。

## 工程实践

官方 repo 给出4种2.1 checkpoints 与 PyTorch Hub/配置；可先比较 B/L 蒸馏版特征的分辨率与显存需求，测深度、遮挡时间一致性或动作条件任务。原版 AC 入口位于 `app/vjepa_droid`，本次未确认2.1专属导航 CDiT、机器人驱动及全量数据均公开；未做 GPU 或真机运行。

## 局限与风险

密集监督的额外开销、局部与全局表征取舍、低层 gripper 计划错误仍存在。导航指标源自开环轨迹，不是闭环避障。共享官方仓主体 MIT；其他依赖及数据另核。

## 关联页面

- [V-JEPA 原版](./paper-vjepa.md)
- [V-JEPA 2 / 2-AC](./paper-vjepa2.md)
- [LeWorldModel](./paper-lewm.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [视觉表征](../concepts/visual-representation-for-policy.md)
- [基于模型的强化学习](../methods/model-based-rl.md)
- [机器人操作任务](../tasks/manipulation.md)
- [Awesome World Models 索引](../entities/awesome-world-models.md)
- [索引技术地图](../overview/sun-awesome-wm-technology-map.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [37页作者原文及代码核对](../../sources/papers/vjepa21_arxiv_2603_14482_full_reading_20261225.md)
- [官方共享 VJEPA2 仓](../../sources/repos/vjepa2.md)
- [历史原文归档与策展映射](../../sources/papers/sun_awesome_wm_2603_14482_v-jepa-2-1-unlocking-dense-features-in-v.md)

## 推荐继续阅读

- [论文](https://arxiv.org/abs/2603.14482)
- [源码及2.1权重](https://github.com/facebookresearch/vjepa2)
