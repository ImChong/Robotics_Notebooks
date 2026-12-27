---
type: entity
project_id: seemo
arxiv: "2612.28024"
project: https://lgai-research.github.io/SeeMo/
tags: [paper, world-models, motion-generation, egocentric, lg, upenn, kaist, cmu]
status: complete
updated: 2026-12-27
summary: "SeeMo 冻结预训练视频与人体动作生成器，仅训练7个时序局部双向桥，实现动作条件第一人称视频生成与视频到全身3D动作重建。"
original:
  - ../../sources/papers/seemo-arxiv-2612-28024.md
  - ../../sources/sites/seemo.md
sources:
  - ../../sources/papers/seemo-arxiv-2612-28024.md
  - ../../sources/sites/seemo.md
related:
  - ../methods/generative-world-models.md
  - ../methods/diffusion-motion-generation.md
  - ./cosmos-3.md
---

# SeeMo：随动而视，随视而动的人体运动世界模型

## 一句话定义

用同一套双向视觉运动桥连接冻结的第一人称视频与3D人体动作生成模型，实现由动作预测未来观察，以及从观察重建全身动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VMB | Visuomotor Bridge | 视觉和运动生成器交互的可训练桥 |
| TLG | Temporally Local Grouped Attention | 仅在时间对应组内联合注意 |
| V2M | Video-to-Motion | 第一人称视频重建人体动作 |
| M2V | Motion-to-Video | 动作条件视频生成 |
| PA-MPJPE | Procrustes-Aligned Mean Per Joint Position Error | 逐帧对齐后关节位置误差 |
| FVD | Fréchet Video Distance | 生成与参考视频分布距离 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 宾夕法尼亚大学、延世大学、韩国科学技术院、卡内基梅隆大学、LG AI Research |
| 作者 | Jungbin Cho 等8人 |
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.28024v1)，2026-12-17；17页含补充7–12节 |
| 项目 | [SeeMo](https://lgai-research.github.io/SeeMo/) |
| 开源 | Code (TBD)，未见模型可运行代码或权重 |

## 为什么重要

人体第一人称视频遮挡大量关节，而人体动作数据常缺少同步视觉。连接两种预训练先验能利用各自的数据规模，又保留双向生成的条件能力。

## 核心原理与训练流程

1. Cosmos3-Edge 4B 视频骨干先适配 NymeriaPlus；动作分支用大规模动捕预训练，七层 Transformer 预测干净动作 x0，冻结 Reasoner 处理文本/图像。
2. 动作每帧283维 = 30个关节的270维位置/6D旋转 + 9维相对canonical变换 + 4维足接触，另有30×3形状；训练采用特征MSE和关节/接触/足部等几何损失。
3. 冻结两个生成器，仅训练7个 VMB，模态分开的 Q/K/V/O 投影，零初始化残差门控。时间局部分组：首帧一对一，其后4动作帧对1视频 latent；97帧共25组，组内双向联合注意，长时依赖由各骨干学习。
4. 50% V2M（干净视频→去噪动作）；50% M2V（首帧与干净动作→去噪未来视频）；桥训练不使用文本或相机位姿，先期视频适配使用相机轨迹。复用已有文本条件，无需再训图像/文字引导能力。

## 流程总览

```mermaid
flowchart TD
 V["NymeriaPlus 视频适配 Cosmos3-Edge"] --> F["冻结视频生成器"]
 M["BONES-SEED / NymeriaPlus 动作预训练"] --> G["冻结动作生成器"]
 F <--> B["训练七个 VMB：局部时间组双向注意"]
 G <--> B
 I["首图及动作"] --> F
 I2["视频、身体形状及可选文本"] --> G
 F --> O["未来第一人称视频"]
 G --> P["3D 全身人体动作"]
```

## 源码运行时序图

**不适用：** 官方项目页 Code (TBD)，没有可核对的模型运行入口。流程图仅依据论文，不冒充代码运行分析。

## 评测

训练112,503窗/151.6小时，测试11,677窗/15.7小时来自71个留出录像，97帧、20fps、256×256。下表为作者报告。

## 基线对比与消融

| 对比 | 结果 | 边界 |
|---|---|---|
| 视频+形状 V2M vs UniEgoMotion 视频+GT相机 | PA-MPJPE 5.92 vs6.34cm（-6.6%） | 全球位置指标并未全面领先，MPJPE15.10 vs11.19cm |
| 同模型 + GT文本 | PA-MPJPE4.81cm、MPJPE12.55cm | 真值文本额外信息；推断文本子集15.83→14.50cm |
| M2V vs EgoControl | FVD 41.00 vs57.66（-28.9%） | SSIM 持平0.581；LPIPS较差0.252 vs0.245 |
| TLG消融 | MPJPE23.44→17.52cm、FVD76.12→67.13 | 1,420窗子集；联合相对单向也有FVD权衡 |
| H200效率 | 注意力前向3.59×、峰值内存最多-77.7% | 35步完整latent采样约12.94/13.43s，不含解码与I/O |

## 结论

SeeMo 说明可以在不共同重训两个生成骨干的情况下学习跨模态耦合，但尚不是机器人低层策略。

- 身体形状和运动先验对遮挡的下肢估计很重要；相机GT对全局位置仍有优势。
- 局部动作误差、全局轨迹误差与视频质量应独立评估。
- 联合双向目标提升互通性，不代表所有单任务指标都更优。
- 训练成本须包括预训练和视频适配；仅桥接阶段冻结骨干。
- 生成视频不可当真实观测，其他人的运动与未见场景内容可能偏离现实。

## 工程实践与局限

可将其作为人体动作生成/视觉监督研究参考，与机器人动作重定向结合前需验证坐标系、接触与可执行性。展示的闭环先生成视频、再重建人体姿态、在3D场景按最后头部姿态渲染下一视角，不等于真机控制。预训练权重、正式代码尚未发布，本次无独立复跑。Nymeria 数据许可 CC BY-NC 4.0 需要单独核对。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [扩散动作生成](../methods/diffusion-motion-generation.md)
- [Cosmos 3](./cosmos-3.md)
- [动作生成纵深](../../roadmap/depth-motion-generation.md)

## 参考来源

- [论文全文与补充材料核读](../../sources/papers/seemo-arxiv-2612-28024.md)
- [官方项目页核对](../../sources/sites/seemo.md)

## 推荐继续阅读

- [SeeMo 原文](https://arxiv.org/abs/2612.28024v1) · [官方项目](https://lgai-research.github.io/SeeMo/)
