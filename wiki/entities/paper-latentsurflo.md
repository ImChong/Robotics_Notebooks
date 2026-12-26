---
type: entity
project_id: latentsurflo
arxiv: "2612.29386"
project: https://anttwo.github.io/latentsurflo/
tags: [paper, 3d-reconstruction, scene-generation, flow-matching, berkeley]
status: complete
updated: 2026-12-25
summary: "通过条件 latent flow 先采样一个合理场景，再由共享 latent 条件点流生成锐利表面和稀疏生成网格；遮挡及视锥外面是推断而非测量，代码与权重待发布。"
original:
  - ../../sources/papers/latentsurflo_arxiv_2612_29386.md
sources:
  - ../../sources/papers/latentsurflo_arxiv_2612_29386.md
  - ../../sources/sites/latentsurflo.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ../methods/robot-simulation-scene-generation.md
  - paper-grog3d.md
---

# LatentSurflo：生成一致的三维表面流

## 一句话定义

输入一张或多张无位姿图像，先用流匹配采样一个场景隐表示，再从该场景采样任意数量的表面点并生成网格；没有观察到的区域是合理补全，不是真实测量。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FM | Flow Matching | 从噪声分布学到目标速度 |
| TSDF | Truncated Signed Distance Field | 表面隐式距离场 |
| CFG | Classifier-Free Guidance | 条件引导 |
| ICP | Iterative Closest Point | 评测时点云配准 |
| ODE | Ordinary Differential Equation | 点流与latent的积分过程 |

## 为什么重要

同一照片可能对应多种背面结构。如果每个点独立选择不同合理表面，会产生厚壳与噪点；让所有点共享一次场景假设能保持薄而连贯的表面。对机器人而言可用作重建候选、仿真场景草稿，不能直接作为安全碰撞地图。

| 核心信息 | 内容 |
|---|---|
| 机构 | 法国国立桥路学校（École Nationale des Ponts et Chaussées）、Kyutai、加州大学伯克利分校（UC Berkeley） |
| 作者 | Antoine Guédon、Nicolas Dufour、Thibaut Loiseau、Angjoo Kanazawa |
| 论文 | arXiv:2612.29386v1；2026-12-17，25页 |
| 官方资源 | [项目页](https://anttwo.github.io/latentsurflo/) 与[代码预告](https://github.com/Anttwo/LatentSurflo)；未发布实现与权重 |

## 核心原理

训练第一段从 DL3DV-10K-Meshed 的约10.5k场景提取球形crop；Dora v1.1 AE用65,536定向点编码成512/1024/2048×64 latent。原TSDF head与新点流共享decoder trunk，22k+22k训练更新。点流以高斯噪声为起点，各点独立解ODE；TSDF梯度作为法向，TSDF损失为隐式正则。对同一场景 latent解码任意点数不受固定体素网格限制。

第二段冻结几何骨干 VGGT-Ω，从4/11/17/23层获得patch token，拼接相对crop的预测三维位置编码，16层宽768 latent transformer（248M）从噪声生成由AE编码的目标latent。可选MoGe-3 额外提供局部细节，不替代多视图几何。400k更新，4 H100；遮挡补全监督来自密集视图重建的场景表面。多个随机seed生成不同的场景假设。

```mermaid
flowchart TD
    G["密集视图重建的GT定向点"] --> AE["场景AE及TSDF/点流"]
    AE --> ZG["冻结编码器产生GT crop latent"]
    I["一张或多张无位姿图像"] --> B["冻结 VGGT-Ω：相机、patch、3D点"]
    B --> LF["条件 latent flow：采样一个场景"]
    ZG --> LF
    LF --> Z["每crop共享场景 latent"]
    Z --> PF["独立点流采样表面点"]
    Z --> N["TSDF 梯度提供法向"]
    PF --> C["嵌套crop融合和稀疏体素结构"]
    N --> C
    C --> M["TSDF提取或TRELLIS.2生成mesher"]
    B --> M
    M --> OUT["完整场景网格假设"]
```

输入以首相机为原点，预测点云中位距离定义场景尺度；默认生成半径1、3、5场景单位的crop并在重叠区域融合，小crop给更高细节。生成网格将点采样占据映射到32³/64³稀疏cell，用冻结1.3B TRELLIS.2 shape transformer（每分辨率额外201M训练参数）和多视图特征/相机条件生成512³/1024³层级网格。可选单目深度法向补充细节也会传入估计错误。

## 工程实践

| 阶段 | 论文数据 |
|---|---|
| 训练 | AE 4×H100 ≈8h；含MoGe-3 latent flow 4×H100 59.1h；mesher 8×A100 70/136.6h |
| 采样 | 单 latent + 30万点，H100 14.0s（1图）、15.8s（16图），峰值12.6GB；50步latent、100步点流 |
| Mesher | 单crop A100 512³约1min，1024³额外约1.5min；不能将14秒说成完整网格耗时 |
| 开源 | 项目页与仅README的代码预告仓，代码/权重待发布；前作 Surflo 不是同一实现 |

源码运行时序图：**不适用**，截至2026-12-25未发布可运行实现；项目页交互浏览器只是展示预计算结果，不能验证推理。

## 重建评测与 Surflo 基线对比

训练数据是密集视图重建的约10.5k实景，不是全场景精确实测。单视图8基准（包含真实/合成与伪真值），多视图2/4/8/16覆盖6基准。按GT对角线的0.1/0.3%阈值评估F1，spread衡量局部表面厚度。各法用GT相机/尺度拟合和ICP配准，不能将分数当作原始尺度定位精度。

| 条件（默认 VGGT-Ω） | LatentSurflo | Surflo |
|---|---:|---:|
| 单图、伪真值 F1@0.1% | 15.8 | 14.3 |
| 单图、测量/合成 F1@0.1% | 13.9 | 9.7 |
| 单图、伪真值 F1@0.3% | 37.9 | 40.7 |
| 16图六基准 F1@0.1% | 32.1 | 21.1 |
| 16图六基准 F1@0.3% | 59.3 | 51.1 |
| 16图 spread（低好） | 0.29 | 1.00 |

同一latent点云转换网格会损失细节：DL3DV留出16图F1@0.1%点45.4、TSDF mesh35.5、1024³生成mesh42.0；单图点22.6、生成mesh17.3。点图方法在测量/合成GT紧阈值可能更精准（MoGe-3 19.5 vs 本文13.9），但覆盖不足；单图遮挡/视锥外完成度有优势，不能说全指标领先。

## 结论

先确定一次共享场景假设能够缓解逐点平均模糊，不能消除遮挡区域的不确定性。

- 区分同一场景latent下的采样与换seed得到不同隐藏结构。
- 区分精度、召回、表面厚度及点云到网格之后的质量损失。
- 比较推理性能时分别报告单crop点采样、完整多crop和mesh生成。
- 真机规划必须用外部标定/传感验证补全几何与尺度，网格不能直接当碰撞真值。
- 待官方模型开放后再验证机器人场景适用性。

## 局限与风险

骨干极端视角失败会传播，远处细结构仍粗糙。生成mesher只在点已有占据cell内生成，无法恢复缺失的表面。训练重建本身有天空/透明物等错误。作者结果未独立复现，无真机控制或仿真碰撞评测。

## 关联页面

- [三维视觉重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [Grog3D](paper-grog3d.md)：另一个稀疏视图生成式场景补全方法，不是同一代码。

## 推荐继续阅读

- [原论文](https://arxiv.org/html/2612.29386v1)
- [官方项目页](https://anttwo.github.io/latentsurflo/)
- [前作 Surflo](https://anttwo.github.io/surflo/)

## 参考来源

- [原论文归档](../../sources/papers/latentsurflo_arxiv_2612_29386.md)
- [项目页归档](../../sources/sites/latentsurflo.md)
