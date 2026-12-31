---
type: entity
project_id: handcrafter
arxiv: "2612.45443"
project: https://handcrafter-project.github.io/
status: complete
updated: 2026-12-31
tags: [paper, hand-pose, video-diffusion, 3d-reconstruction, manipulation, tsinghua, scut]
summary: "由单目手物视频几何 warp 与合成多视角扩散隐表示，联合恢复相机系双手 MANO；严重遮挡下 ARCTIC presence-aware MPJPE 11.21 mm，未见真机控制验证，代码待开放。"
original: ../../sources/papers/handcrafter_arxiv_2612_45443.md
sources:
  - ../../sources/papers/handcrafter_arxiv_2612_45443.md
  - ../../sources/sites/handcrafter.md
related:
  - ./paper-vidihand.md
  - ../methods/macrodata-egocentric-hand-action.md
  - ../tasks/manipulation.md
---

# HandCrafter：多视角视频扩散先验辅助单目三维手运动重建

## 一句话定义

从单目手物交互视频和相机内参，构造几何对齐但有缺口的合成新视角条件，在扩散特征空间聚合跨视角信息，直接估计双手相机系 MANO，而非依赖检测后裁剪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HOI | Hand-Object Interaction | 手物交互 |
| MANO | Model with Articulated Hand and Shape | 参数化手形与关节模型 |
| DiT | Diffusion Transformer | 扩散模型骨干 |
| MPJPE | Mean Per Joint Position Error | 平均关节误差 |
| CT | Camera-space Translation | 相机系平移误差 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Zimu Zhang、Chenghong Li、Ziming Quan、Lingwei Dang、Wei Min、Yebin Liu |
| 机构 | 清华大学、华南理工大学、Shadow AI |
| 版本 | arXiv v1，2026-12-28 |
| 任务 | 单目 HOI 视频双手重建，非机器人策略 |

## 为什么重要

在持续遮挡下，时间关联未必提供缺少的空间证据。合成视角给出可能的几何先验；若服务于机器人示范数据，必须区分合成推断、客观几何标签和实际物理接触，不能把合理外观作为真实抓握轨迹的认证。

## 核心机制

- Wan2.1-T2V-1.3B 视频模型扩展 Plücker 相机 adapter 和同时间 View Attention；输入视角拼接原始 latent，其他视角拼接 warp latent，并增加四个来源标记通道。
- 第15层提取视频 token、卷积压缩给共享手支路：每视角自注意力→跨视角注意力→对相应视频 token 交叉注意力。每个时间 latent 对应四帧，八个查询分别对应左右手。
- 聚合解码器输出共享姿态（每手每帧45维）、10维形状和存在置信度，逐视角解码全局旋转与平移。六个锚点（腕+五 MCP）预测二维位置与 focal-normalized log-depth；将锚点反投影后平均与零平移 MANO 的差求平移。相机系误差不可等同世界系轨迹。
- 阶段 I：49帧640×480，五套多视 HOI（7,986 clips）、SynCamVideo 3,401、HOIGen-1M 清洗后15,736；单目样本通过相机采样、可见性过滤、源视重投影产生与原帧对齐的退化片段。阶段 II 冻结视频分支，由单视角逐步转至最多4个新视角（夹角≤85°）训练多视手分支。8×A100 80 GB，3+2+3天，学习率1e-4。

## 流程总览

```mermaid
flowchart LR
 A["单目 HOI 视频及内参"] --> B["VGGT-Omega 深度及动态点云"]
 B --> C["指定目标相机 warp 与空缺"]
 A --> D["Wan VAE"]
 C --> D
 D --> E["DiT 多视角隐表示与相机条件"]
 E --> F["第15层特征复制及共享手分支"]
 F --> G["聚合 decoder：双手姿态形状置信"]
 F --> H["逐视角 decoder：旋转、锚点及深度"]
 G --> I["相机坐标 MANO 网格及手轨迹"]
 H --> I
```

## 源码运行时序图

**不适用**：截至 2026-12-31，官方项目页 Code 按钮无有效链接，未核实作者发布的可运行实现与权重。上图描述论文架构，不是源码运行轨迹。

## 实验评测与对比

| 论文表2（作者报告） | F1 | MPJPE-p mm | PA-MPJPE-p mm | CT-p m |
|---|---:|---:|---:|---:|
| ARCTIC | 0.9960 | 14.02 | 6.57 | 0.1593 |
| DexYCB | 0.9151 | 14.61 | 6.74 | 0.0430 |
| HO-Cap 留出 | 0.9801 | 21.09 | 8.27 | 0.0652 |

严重遮挡 ARCTIC 子集按渲染遮挡判定：至少一手在≥50%采样帧遮挡≥90%。HaPTIC F1 0.7698、MPJPE-p 55.49 mm；HandCrafter 0.9976、11.21 mm。presence-aware 指标把漏检加入惩罚、而非只平均匹配手。MPJPE 去腕平移，PA 进一步 Procrustes 对齐；二者不能替代 CT。并非全指标领先：附录同训练数据重训 ViDiHand 的 ARCTIC CT-p 0.0549 m、HO-Cap PA-MPJPE-p 7.70 mm 优于 HandCrafter 对应 0.1593 m 和 8.27 mm。

## 工程实践与局限

一次去噪前向即输出手姿，生成视频质量可随更多去噪步增加。附录 A.5 在1/2/3新视角预处理为8.98/7.62/6.61 FPS、峰值13.23/13.26/13.30 GB，主干27.81/17.88/12.90 FPS，8.73/9.60/10.47 GB；非实时闭环测量，也未测 RTX3070。论文明确大幅相机运动（尤其 egocentric）仍困难。用于第一视角数据生产需另行检验，不应由示例直接外推。原数据、几何模型、Wan 和 MANO 组件授权分别核对；官方页面仅发布论文与展示。未执行模型或独立复现。

## 结论

HandCrafter 用合成新视角扩散特征提供遮挡下的空间先验，而不是将未知遮挡处变成传感器测量。
- 比较时使用包含漏检的 presence-aware 指标，区分相对姿态和绝对位置。
- 固定同一数据与预算比较单视角先验、跨视角分支及逐视角解码；不是单一平均分全面领先。
- 机器人数据应检查大相机运动、遮挡歧义及手物穿透，随后做独立重定向与物理验收。

## 关联页面

- [ViDiHand](paper-vidihand.md)：同类视频扩散手重建，主要原始面向第一视角。
- [Macrodata Egocentric 手动作管线](../methods/macrodata-egocentric-hand-action.md)：相机运动、遮挡率与世界坐标标注的工程对照。
- [Manipulation](../tasks/manipulation.md)：手几何估计与真机接触控制分工。
- [接触操作纵深](../../roadmap/depth-contact-manipulation.md)：Stage 2 的示范数据入口。

## 参考来源

- [论文通读归档](../../sources/papers/handcrafter_arxiv_2612_45443.md)
- [官方项目页核查](../../sources/sites/handcrafter.md)

## 推荐继续阅读

- [原文 v1](https://arxiv.org/html/2612.45443v1)，附录 A.4/A.8 的 presence-aware 指标和对照。
