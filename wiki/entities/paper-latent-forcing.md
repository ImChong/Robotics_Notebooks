---
type: entity
status: complete
updated: 2026-12-03
project_id: latent-forcing
arxiv: "2602.11401"
venue: "ICML 2026"
project: https://proceedings.mlr.press/v306/baade26a.html
code: https://github.com/AlanBaade/LatentForcing
tags: [paper, image-generation, pixel-diffusion, diffusion-transformer, imagenet]
original:
  - ../../sources/papers/latent_forcing_arxiv_2602_11401.md
sources:
  - ../../sources/papers/latent_forcing_arxiv_2602_11401.md
  - ../../sources/repos/alanbaade_latent_forcing.md
related:
  - ../concepts/diffusion-transformer.md
  - ../concepts/diffusion-model.md
  - ../methods/diffusion-policy.md
  - ../methods/diffusion-motion-generation.md
  - ./paper-dit-scalable-diffusion-transformers.md
  - ./paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md
summary: "Latent Forcing 在同一扩散 Transformer 内分别调度视觉潜表征与 RGB 像素，先形成语义条件再生成细节，采样结束直接输出像素。"
---

# Latent Forcing: Reordering the Diffusion Trajectory for Pixel-Space Image Generation | 重排扩散轨迹的像素空间图像生成

## 一句话定义

Alan Baade、李飞飞等提出 Latent Forcing：同一个扩散模型先去噪视觉特征，再用它引导像素去噪；最终只输出 RGB，不需要单独的潜空间图像解码器。

## 英文缩写速查

| 缩写 | 英文全称 | 这里指什么 |
|---|---|---|
| DiT | Diffusion Transformer | 去噪网络主干 |
| FID | Fréchet Inception Distance | 衡量生成样本与真实图像特征分布距离，越低越好 |
| CFG | Classifier-Free Guidance | 合并带条件与无条件预测的引导方式 |
| REPA | Representation Alignment | 以表征对齐作为训练目标的对照路线 |
| EMA | Exponential Moving Average | 评测时可加载的滑动平均模型参数 |

## 为什么重要

传统潜扩散依赖解码器把压缩表征转为图像；直接像素扩散又必须同时学结构和细节。Latent Forcing 把视觉表征当作中间草稿，不把它设为最终图像的唯一信息瓶颈。

## 核心机制

训练时从同一真实图像取得 RGB 与 DINOv2（或 Data2Vec2）特征，各自采噪声时间变量，同一 Transformer 接收两个时间嵌入，并联合学习恢复两支输入。主实验使用级联调度：先推进潜表征去噪，再在该状态条件下推进像素分支。多调度训练则用于研究改变去噪路径的影响。与 REPA 不同，所生成的潜表征在推理中也参与条件建模，最终才丢弃。

```mermaid
flowchart LR
    A["训练图像"] --> B["RGB 和视觉编码特征"]
    B --> C["分别加噪并输入双时间条件"]
    C --> D["联合训练同一 DiT"]
    E["采样：像素与潜表征各自从噪声起步"] --> D
    D --> F["先形成潜表征，再推进像素去噪"]
    F --> G["丢弃潜表征，保留 RGB"]
```

## 实验与评测

ICML 定稿表 11，ImageNet 256×256、200 epoch、FID-50K（越低越好）：

| 模型 | 参数 | 无引导 | 有引导 |
|---|---:|---:|---:|
| JiT-L | 459M | 16.21 | 2.79 |
| LF-DiT-L | 465M | 7.20 | 2.48 |

作者的 SOTA 主张限于其算力尺度下 **Transformer 像素生成**。同一张表中，像素扩散 SiD2 的有引导 FID 为 1.73，潜扩散 RAE 为 1.13；训练规模与设置不同，不支持「所有像素扩散或图像生成第一」。表 9、10 为 80 epoch 实验，不与表 11 混用。

## 与其他工作对比

对照 ICML 2026 定稿 §1–2、§4、§5.5–5.7 及表 9–11，Latent Forcing 与主要相关路线的差异如下：

| 对比路线 | 代表工作 | 信息顺序 / 表示形式 | 无损像素重建（PSNR） | ImageNet 256×256 代表结果（FID-50K↓） | 核心差异与定位 |
|---|---|---|---|---|---|
| 像素扩散 Transformer | JiT-L | 仅像素直接 $x$-预测 | 是（$\infty$，0 解码器参数） | 80 ep: 25.18 (U) / 5.64 (G)；200 ep: 16.21 (U) / 2.79 (G) | 沿用 JiT 预测目标，但加入语义潜表征先生成顺序，80 ep 无引导降 2.5× |
| 像素扩散 + 表征蒸馏 | JiT+REPA | 像素去噪 + 编码器特征对齐损失 | 是（$\infty$，0 解码器参数） | 80 ep: 18.60 (U) / 4.57 (G)；无条件 35.04 (U) / 24.40 (G) | REPA 仅作训练期对齐且后期收益减弱；LF 在推理时显式先生成潜表征条件（80 ep 无引导 9.76 vs 18.60） |
| 潜空间扩散 | SD-VAE / RAE / REPA-E | 经有损编码器压缩至潜空间再解码 | 否（PSNR 18.09–32.48，需 41M–415M 解码器） | RAE 800 ep: 1.51 (U) / 1.13 (G)；REPA-E 1480 ep: 1.69 (U) / 1.12 (G) | 潜扩散收敛与绝对 FID 仍占优，但有编码信息损失；LF 以零解码器损失换取端到端像素输出（200 ep: 7.20 / 2.48） |
| 多时间自回归扩散 | [Diffusion Forcing](./paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md) | 时序序列独立噪声级 + 编解码 | 视编解码器而定 | —（面向序列/视频） | DF 面向时序自回归与 token 空间；LF 将双时间变量用于单图内确定性特征+原始像素联合去噪 |
| 联合图文/特征空间 | ReDi / RCG | DINOv2+VAE 联合分布 / 仅生成 `[CLS]` | 否（ReDi 依赖 VAE） | — | LF 建模确定性特征与像素（$P(Y\|X)=1$），直接优化像素分布 $P(X)$ 且生成全空间 $16\times 16$ 特征网格 |

## 工程实践

作者公开了 [MIT 代码](https://github.com/AlanBaade/LatentForcing)和[检查点](https://huggingface.co/AlanBaade/LatentForcing/tree/main)。复现时区分默认 AutoGuidance 与系统级对比的 Interval CFG；锁定检查点、调度、求解步数及 50,000 张样本，再比较 FID。README 的 Interval CFG 复跑为 2.4500，是作者公开代码的独立结果，不覆盖论文表 11 的 2.48。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant M as main_jit.py
    participant E as engine_jit.evaluate
    participant D as DenoiserCoT.generate
    participant S as 双分支 ODE 求解器
    participant F as torch-fidelity
    M->>M: 构建 DenoiserCoT 并恢复检查点
    M->>E: evaluate_gen 进入评测
    E->>E: 切换 EMA 并准备分布式类别标签
    E->>D: 按批次生成
    D->>D: 初始化两路噪声并构建成对时间表
    D->>S: 迭代 Heun，末步 Euler
    S-->>D: 更新后的像素与潜表征
    D-->>E: 仅返回像素
    E->>E: 反归一化与保存 PNG
    E->>F: 主进程基于参考统计计算指标
```

## 局限与风险

结果主要支撑 ImageNet 静态单图生成；没有验证机器人动作、视频时序一致性或世界模型的物理有效性。训练仍使用外部预训练视觉编码器提供目标表征；「不需要独立解码器」不等于「不需要预训练编码器」。

## 结论

关键变化是控制信息出现的顺序，而不只是增加一个视觉表征损失。可借鉴的是把不同信息流的去噪时机当成设计变量，但需在目标任务重新验证。

## 关联页面

- [扩散 Transformer](../concepts/diffusion-transformer.md)：对照标准 DiT 的时间条件。
- [Diffusion Forcing](./paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md)：对照多时间变量在时序自回归与非自回归单图空间中的不同用法。
- [Diffusion Policy](../methods/diffusion-policy.md) 与 [扩散运动生成](../methods/diffusion-motion-generation.md)：对照动作或运动里的输出空间；不是本文已验证的用例。

## 参考来源

- [ICML 2026 定稿](https://proceedings.mlr.press/v306/baade26a.html) · [论文归档](../../sources/papers/latent_forcing_arxiv_2602_11401.md) · [源码核对](../../sources/repos/alanbaade_latent_forcing.md)

## 推荐继续阅读

先看原论文图 2–3、表 11 与附录 A.2–A.3，区分调度消融和跨系统对比。
