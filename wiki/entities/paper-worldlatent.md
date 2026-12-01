---
type: entity
project_id: worldlatent
arxiv: "2611.31209"
venue: "arXiv preprint"
project: https://worldlatent.github.io/
tags: [paper, google, umd, 4d-reconstruction, world-model, diffusion-transformer, video-generation]
status: complete
date: 2026-11-23
updated: 2026-12-01
summary: "WorldLatent 把 RGB 视频、深度和像素对齐的相机射线融合到一个 4D 潜空间，用同一个 14B 去噪模型做几何估计、文本生成和深度条件的外观重渲染。"
original:
  - ../../sources/papers/worldlatent_arxiv_2611_31209.md
sources:
  - ../../sources/papers/worldlatent_arxiv_2611_31209.md
  - ../../sources/sites/worldlatent.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
  - ./paper-moge-4d.md
  - ./paper-worldbridge-scattered-views.md
  - ../../roadmap/depth-real2sim.md
---

# WorldLatent：感知与生成共用的 4D 潜空间 / A Unified 4D Latent Space for World Perception and Generation

## 一句话定义

**WorldLatent** 将视频颜色、逐帧深度和像素对齐的相机射线融合为同一个时空潜张量，用同一组模型权重从不同条件补全它：视频估几何、文本生成动态场景，或拿深度约束外观重渲染。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VAE | Variational Autoencoder | 压缩与解码共享的 4D 潜张量 |
| DPT | Dense Prediction Transformer | 此处用多层特征融合时空对齐的模态 token |
| DiT | Diffusion Transformer | 在共享潜空间去噪并使用文本交叉注意力 |
| NFE | Number of Function Evaluations | 去噪网络调用次数，不是墙钟延迟 |
| AbsRel | Absolute Relative Error | 深度绝对相对误差，越低越好 |
| AUC | Area Under the Curve | 表 2 的 AUC@30 是相机姿态阈值曲线面积 |

## 核心信息

| 项 | 内容 |
| --- | --- |
| 机构 | 马里兰大学学院公园分校、谷歌 |
| 作者 | Jingxi Chen、Yujia Chen、Cornelia Fermüller、Yiannis Aloimonos、Wen-Sheng Chu、Du Tran |
| 论文 | [arXiv:2611.31209v1](https://arxiv.org/abs/2611.31209v1)，2026-11-23；[HTML](https://arxiv.org/html/2611.31209v1) · [PDF](https://arxiv.org/pdf/2611.31209v1) |
| 模型 | 约 528M 参数的 WorldVAE；14B 扩散骨干由 Wan2.1-T2V-14B 全参数微调，1.3B 主要用于消融 |
| 开放状态 | [官方项目页](https://worldlatent.github.io/)公开论文和案例；截至 2026-12-01 未见项目代码、权重、训练数据包的官方发布入口 |

## 为什么重要

区别不只是“同一个网络多接几个输出头”。感知和生成都把**同一个完整潜张量**当目标；例如第一次用 RGB 估计出的深度，可成为同一模型第二次推理的条件。对机器人视觉，这是检查感知产物能否直接用于几何约束的数据增强的一种研究设计，而非可直接接入在线控制的策略。

## 核心原理

1. **先学表示。** 用四个编码器分别处理 RGB、深度、Plücker 射线方向和射线矩；后两者共同编码每个像素的相机射线。DPT 将各尺度特征融合为 32 通道潜张量，四个解码器分别恢复原模态。点图损失由深度及射线反投影得到，用来检验跨模态几何一致性。WorldVAE 训练接受缺失模态，以便之后编码部分观测。
2. **再学补全。** 冻结 WorldVAE，用同一 DiT 接收加噪的完整潜变量、部分视觉条件和可选文本。每次训练采样一种任务，统一做去噪。推理则从高斯噪声出发；不是先独立生成视频、再用外部网络追算深度。
3. **按任务读取输出。** 单目 RGB 不带文本时主要读取深度、相机和反投影点图；只有文本时一起生成 RGB、深度和相机运动；深度加新文本时主要读取新 RGB。后者固定的是输入深度条件，不是用硬几何约束保证输出中每个像素都不变。

### 流程总览

```mermaid
flowchart TB
  A["第一阶段：RGB、深度、射线方向和射线矩"] --> B["四路编码器与 DPT 融合"]
  B --> C["共享 32 通道时空潜张量"]
  C --> D["四路解码器及重建监督"]
  B --> E["冻结 WorldVAE，编码可见模态"]
  V["RGB / 无视觉输入加文本 / 深度加文本"] --> E
  E --> F["同一 14B DiT 条件去噪"]
  G["推理初始高斯噪声"] --> F
  F --> H["完整潜张量，经冻结解码器"]
  H --> I["RGB 视频、深度和相机射线"]
  I --> J["按任务取输出；深度与射线可反投影为点图"]
```

## 实验与对比

| 证据 | 作者报告 | 解读 |
| --- | --- | --- |
| 表 1：表示效率 | 17 帧、512×512 下，WorldVAE 保持 RGB 基座的 5,120 个 DiT token；RGB 重建 PSNR 32.23 dB，对照 35.13 dB | token 数不变不等于画质不变，也不是端到端延迟测量 |
| 表 2：零样本几何 | WorldLatent-14B 的 8 次去噪在 Sintel、Bonn、ScanNet 的 δ₁ 分别为 0.769、0.961、0.978。Sintel 的 DA3-Giant 为 0.763；AbsRel 则是 0.247 对 0.194 | 对齐协议下部分指标可比，不代表全面领先；深度对齐结果不能证明免标定米制尺度 |
| 表 3：文本生成 | 55 个留出片段/提示对上，相机旋转量 30.45°、VBench 动态度 0.964，Wan 基座分别为 0.99°、0.400；CLIP-T 则是 0.243 对 0.264 | 更强运动不是所有维度都变好；这里只对照同一规格下的短片段 |
| 图 4、6：深度重渲染 | 用同一模型先估深度，再以相同深度加不同文本合成；示例的潜变量线性投影中，正交几何分量近似不变 | 是案例和诊断证据，不是严格解耦或无漂移保证 |

## 结论

现有证据支持将 WorldLatent 看作**统一短片段感知与生成的研究原型**，而非几何、画质与时延三项都优于专精模型的替代品。

- 做几何选型时，同时对照 AbsRel、δ₁ 和位姿误差，保留尺度对齐和推理步数设置。
- 做外观增强时，先固定深度和摄像机条件，再检查遮挡边、点图与重投影误差，而非只看视频是否逼真。
- 若目标是可交互仿真，额外验收度量尺度、碰撞体、关节与物性，并检查跨片段时空一致性。

## 源码运行时序图

**不适用。** 官方资料未给出可运行的 WorldLatent 实现或权重。上图描述论文数据流，不是实际源码调用时序。

## 工程实践

- 附录 B 是重建配置的起点：感知 8 次去噪，不用文本引导；生成与重渲染均用 25 步，提示引导强度不同。论文的 ~140 万训练片段包含真值和 DA3-Giant 伪标签，复现实验应固定来源与切分，勿把论文列举的公开数据理解为可直接下载的训练集。
- 借鉴论文做内部门槛时，应将视角扰动、真实尺度、短片之间的漂移和吞吐分开量化。17 帧和 NFE 是实验设置，不能外推到实时视频流。

## 局限与风险

- 只公布短片段设置，未验证任意长度、动作条件、机器人闭环收益或物理交互资产。深度条件下的改外观也不等于改变几何、关节和动态物理。
- 训练跨任务会有容量竞争：1.3B 消融中，联合模型在若干单任务指标落后；14B 的结果不构成进一步扩大规模后仍保持同样权衡的证据。
- 目前还不能独立核对端到端硬件时延、权重输出或复现训练数据混合；不据项目演示判断部署成熟度。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md) — 把对齐后的深度评价与真实尺度标定分开。
- [生成式世界模型](../methods/generative-world-models.md) — 本例是共享潜表示的视觉世界模型，没有动作条件或闭环世界预测。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md) — 生成的 RGB、深度、点图是视觉输入，不自带可交互资产属性。
- [MoGe-4D](./paper-moge-4d.md) — 对照直接估计跨帧点对应及位姿的感知路径。
- [Real2Sim 纵深 Stage 1](../../roadmap/depth-real2sim.md) — 区分几何重建、外观补全和仿真资产。

## 参考来源

- [论文 v1 核读归档](../../sources/papers/worldlatent_arxiv_2611_31209.md)
- [作者项目页与发布状态归档](../../sources/sites/worldlatent.md)

## 推荐继续阅读

- [WorldLatent 项目页：感知、生成与重渲染演示](https://worldlatent.github.io/)
- [论文附录 B：训练与数据细节](https://arxiv.org/html/2611.31209v1#A2)
