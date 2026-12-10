---
type: entity
project_id: metacircle-better-world-models
project: https://metacircleai.github.io/better-world-models/
tags: [metacircle-ai, tsinghua, fudan, world-models, model-architecture, motion-tracking, video-generation]
status: complete
updated: 2026-11-30
summary: MetaCircle AI 用 G1 跟踪策略、CLEVRER 视频表征和 Atari 扩散去噪三个案例比较网络信息流；需要区分结构消融、训练工程加速和固定规则的 Speedrun 纪录。
related:
  - ./metacircle-supermimic-speedrun.md
  - ./paper-supermimic.md
  - ./paper-vjepa2.md
  - ./paper-sa-2405-12399-diamond-diffusion-for-world-modeling-visual-deta.md
  - ../concepts/functional-taxonomy-world-models.md
  - ../methods/model-based-rl.md
  - ../methods/generative-world-models.md
original:
  - ../../sources/blogs/metacircle-better-world-models.md
sources:
  - ../../sources/blogs/metacircle-better-world-models.md
  - ../../sources/repos/metacircle-supermimic-speedrun.md
---

# How Much Better Can World Models Get by Changing Only the Architecture? | 只换架构，世界模型还能强多少？

## 一句话定义

MetaCircle AI 的研究博客比较三处可以替换的网络：跟踪策略如何合并历史状态和未来参考、视频编码器如何表示运动、以及扩散去噪器何时把干净历史与带噪目标帧融合。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| V-JEPA | Video Joint-Embedding Predictive Architecture | 预测被遮挡视频的潜表征 |
| MLP | Multi-Layer Perceptron | SuperMimic 的原跟踪策略与新版动作读出 |
| FVD | Fréchet Video Distance | 视频级生成距离 |
| LPIPS | Learned Perceptual Image Patch Similarity | 逐帧感知距离 |
| AUC | Area Under the Curve | 评估碰撞预测分类器 |

## 为什么重要

控制实验改的是 **policy** 而非可微动力学网络，视频案例改的是 encoder，扩散案例改的是 denoiser。三者的共性不是同一套骨干模板，而是针对输入角色重排信息交互；也对照了[基于模型的强化学习](../methods/model-based-rl.md)与[生成式世界模型](../methods/generative-world-models.md)所优化的不同目标。

## 核心原理

1. **控制：** 先让 10 帧本体历史与 10 帧参考在联合注意力中相互读取，再分别用各自的 SwiGLU 精炼，最后汇总为 29 关节目标。两组投影分开，避免基线在看到状态前就把全部参考压成单个 32 维码。
2. **表征：** 缩小版 V-JEPA 同一输入 token 下加入相邻帧差，经时空局部卷积和时间注意力显化运动，再让全局时空分支通过 cross-attention 读取。该结构先在简化 2D 碰撞题找到，再在 CLEVRER 从头训练，未迁移权重。
3. **生成：** Krull 的 DIAMOND 改造用深多尺度分支处理干净历史和帧差，用浅全分辨率分支处理当前带噪帧及条件，末端才融合。动作条件与 EDM 目标留在生成协议内。

```mermaid
flowchart LR
  H["本体历史 + 未来参考"] --> J["联合注意力 → 分组精炼"] --> A["关节目标"]
  P["视频 patch tokens"] --> M["帧差运动分支 + 全局注意力"] --> C["冻结表征后训练碰撞读出"]
  F["干净历史、帧差 + 当前带噪帧"] --> D["多尺度与全分辨率分支后融合"] --> V["生成下一帧并递归"]
```

## 实验与评测

| 案例 | 作者报告 | 条件 |
|---|---|---|
| SuperMimic 策略 | 平均回报 0.897 → 0.938，9.12M → 1.67M 参数 | 单 A100 各 45 分钟，同配方；分层抽样 10,000 段。等墙钟而不是等更新步数 |
| CLEVRER 碰撞存在性 | 平衡准确率 59.0% → 85.7%，AUC 67.0 → 93.4 | 32 帧预测接下来 16 帧，8,000 段预训练、1,000 段测试，均 19.9M 参数含读出；仅基线需学习率 warmup |
| CLEVRER 四问 | 原视频 21.1 → 60.3，最强扰动 13.3 → 41.8 | 另问次数、首次时间和区域；分数以随机为 0，不是绝对准确率 |
| DIAMOND / Krull | FVD 13.62 → 11.11，LPIPS 0.0383 → 0.0355，4.41M → 4.19M 参数 | 约 50 万帧、同 EDM 目标和 10 万训练步；512 段固定 50 帧 rollout，三 seed 均值 |

## 工程实践

- 做策略归因时先固定奖励、数据、采样、优化器和时间预算；另做等更新步数与等墙钟两种对照。评测同时记录均值、失败片段与尾部表现。
- 博客约 **26.6 分钟**是另外带工程优化的 H100 曲线，对照论文约 3 小时的回报门槛，排除评测；不要当成纯结构消融或与[竞速的 27.57 / 16.08 分钟](./metacircle-supermimic-speedrun.md)共用计时定义。
- 只有控制案例的实验实现可在 Speedrun 仓库核对；其[源码运行时序](./metacircle-supermimic-speedrun.md#源码运行时序图)不适用于 CLEVRER 或 DIAMOND。博客仓库只构建静态文章，不是训练入口。

## 源码运行时序图

不适用：`MetaCircleAI/better-world-models @ 504aa15` 仅为博客静态站点源码（`build.py` 与 `content/`）；其中控制对比实验的可运行训练与评测入口（`run.sh` → `tools/run_record.py`）位于独立竞赛仓库 `MetaCircleAI/supermimic-speedrun @ d5a9519`。

## 局限

博客开篇的 49.6% 概括了异构案例，不能当作统一指标上的平均提升或机器人成功率。CLEVRER 对照是缩小版 V-JEPA、非官方 V-JEPA 2 大模型，warmup 配置亦不同；Krull 是单游戏且给定测试真动作，画质改进未验证能提高 Atari 策略得分。控制侧固定动作库回报不能推导未见动作或真机鲁棒性。

## 关联

- [SuperMimic 原论文](./paper-supermimic.md) · [SuperMimic Speedrun](./metacircle-supermimic-speedrun.md)
- [V-JEPA 2](./paper-vjepa2.md)（不同模型） · [DIAMOND 原论文](./paper-sa-2405-12399-diamond-diffusion-for-world-modeling-visual-deta.md)
- [世界模型功能分类](../concepts/functional-taxonomy-world-models.md)

## 参考来源

- [官方博客与原文归档](../../sources/blogs/metacircle-better-world-models.md)
- [Speedrun 规则、代码和训练记录归档](../../sources/repos/metacircle-supermimic-speedrun.md)

## 推荐继续阅读

- [英文原文](https://metacircleai.github.io/better-world-models/) · [官方中文版](https://metacircleai.github.io/better-world-models/zh/)
- [CLEVRER 原论文](https://arxiv.org/abs/1910.01442) · [原始 V-JEPA](https://arxiv.org/abs/2404.08471)
