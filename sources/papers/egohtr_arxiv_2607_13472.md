# EgoHTR: Egocentric 4D Demonstrations of Human Terrain Traversal

> 来源归档（ingest）

- **标题：** EgoHTR: Egocentric 4D Demonstrations of Human Terrain Traversal
- **缩写：** **EgoHTR** / Egocentric Human-Terrain Reconstruction
- **类型：** paper / dataset / 4d-reconstruction / human-motion / perceptive-locomotion / humanoid
- **arXiv：** <https://arxiv.org/abs/2607.13472>（[v2 PDF](https://arxiv.org/pdf/2607.13472v2)，2026-10-29）
- **HTML：** <https://arxiv.org/html/2607.13472v2>
- **通读：** 已完成
- **复核：** v2 正文与附录 A–D；踏石消融仍是表 3，新增流程耗时和失效模式为表 4，HMR 对照为表 5；附录 D.3 为策略训练与部署。
- **项目页：** <https://egohtr.github.io>
- **机构：** 苏黎世联邦理工（ETH Zürich）；斯坦福大学（Stanford）；加州大学伯克利分校（UC Berkeley）；慕尼黑工业大学（TU Munich）
- **作者：** Alex Brandes、Haig Conti Georges Sajelian、Manthan Patel、Dominik Hollidt、Chenhao Li、Matthias Heyrman、Oliver Hausdörfer、Manuel Kaufmann、Xi Wang、Jonas Frey、Angela P. Schoellig、Christian Holz、Marc Pollefeys、Marco Hutter 等
- **状态：** arXiv 预印本（约 2026-07-15）；**CoRL 2026 accepted**（项目页 / HF README）
- **入库日期：** 2026-07-21
- **开源再核查：** 2026-09-12 — **数据集已发布** <https://huggingface.co/datasets/leggedrobotics/egohtr>（~719 GB）；项目页 **Code (coming soon)**；GitHub org `egohtr` 仍仅 `egohtr.github.io` 站点仓
- **一句话说明：** 用 Aria 眼镜 + Rokoko IMU 服 + Leica BLK2GO 扫描，在 rough terrain 上采集 **55** 条场景对齐的 4D 人体运动（约 **1.37 h / 150k** 帧），并以此训练 Unitree G1 感知 locomotion。

## 摘录 1：问题与贡献

- **动机：** 无结构地形上的人形穿越仍难；纯 RL 依赖重奖励工程，而基于人类先验的 mimic 又缺 **场景对齐、粗糙地形** 的多模态数据。现有数据集要么无稠密场景、要么仅室内/平地/受限空间，或依赖外视重建精度不足。
- **贡献（论文三条）：**
  1. **可扩展重建管线**（可穿戴 + 便携扫描），面向社区续采。
  2. **EgoHTR 数据集**：7 场景、8 被试、55 序列、多模态（SMPL-X、ego/exo Aria、场景 mesh、可选固定相机与 mocap GT）。
  3. **应用**：HPS / 4D human-scene 重建基准；厘米级参考运动支撑感知 locomotion（G1 真机）。
- **关键词：** Terrain Traversal、4D Reconstruction、Human Motion Dataset、Mimic。

**对 wiki 的映射：** 升格 [`wiki/entities/paper-egohtr.md`](../../wiki/entities/paper-egohtr.md)；交叉 [人形参考运动数据集选型](../../wiki/comparisons/humanoid-reference-motion-datasets.md)、[AMASS](../../wiki/entities/amass.md)、[Locomotion](../../wiki/tasks/locomotion.md)、[Terrain Adaptation](../../wiki/concepts/terrain-adaptation.md)、[Motion Retargeting](../../wiki/concepts/motion-retargeting.md)、[OmniRetarget](../../wiki/entities/paper-hrl-stack-03-omniretarget.md)。

## 摘录 2：采集与三阶段重建

- **核心传感器：** Project Aria Gen.1（头戴 ego）、Rokoko Pro II（IMU 全身）、Leica BLK2GO（稠密场景）；可选第二副 Aria（exo）与固定相机。
- **重建流水线：**
  1. **Body model：** MoCap → SMPL-X（手/脸固定 identity）；旋转重定向 + IK 精修（对齐 GMR 思路）。
  2. **Temporal：** 开场拍手同步；弃用硬线 PPS，换移动自由度；跨传感器对齐经验上 < 60 ms；序列上限约 5 min 以控时钟漂移。
  3. **Spatial：** 身体锚定 Aria SLAM 轨迹（头–眼镜静态平移）；VGGT 粗对齐 + ICP 将 Aria 点云配准到扫描场景，得世界系下人–场景耦合。
- **设计取舍：** 便携商用传感器，在「可野外部署」与「厘米级精度」之间折中；相对纯外视优化管线更抗遮挡与高动态。

**对 wiki 的映射：** 实体页「流程总览」；与 [Motion Retargeting](../../wiki/concepts/motion-retargeting.md) / [GMR](../../wiki/methods/motion-retargeting-gmr.md) 对照上游数据质量。

## 摘录 3：数据集规模与精度

- **规模：** 7 场景（办公室、实验室跑酷厅、健身房、户外废墟等，约 25–1000 m²）；动作含 parkour、爬、翻、窄道、踏石、楼梯等；55 序列 / 1.37 h / ~150k @ 30 fps；平均序列约 90 s；36 序列含第二视角 Aria（0.88 h）；约 0.7 h 标记 mocap GT 测试子集。
- **局部精度（相对 mocap GT）：** MPJPE **73.2 mm**、PA-MPJPE **54.3 mm**；相对 SLOPER4D（78.01 / 55.4）在更难动态/粗糙地形下仍略优（约 −6.2% / −2.0%）。
- **全局（自称首个报告全局 HPS 的人–场景运动数据集之一）：** W-MPJPE **151.3 mm**、WA-MPJPE **66.7 mm**、RTE **0.09%**（mocap GT 子集，~72.6k 帧量级）。
- **定性：** 粗糙地形上脚滑、穿地、时序抖动较少；管道/箱体等强遮挡场景仍可用。

**对 wiki 的映射：** 实体页「数据集速查」；更新 [人形参考运动数据集选型](../../wiki/comparisons/humanoid-reference-motion-datasets.md)。

## 摘录 4：下游感知 locomotion 与精度必要性

- **训练：** 按参考 clip 分别训 Unitree G1 专家；PPO；actor 观测本体 + 重定向关节指令 + yaw 对齐地形高度扫描；除 mimic 奖励外加 **时间脚接触奖励**（稀疏踏石上尤为关键）；自适应参考状态初始化（仅无穿透帧）。
- **消融（Table 3，5 seeds）：** stepping stones 上加接触奖励：Max SR **67% → 72%**，收敛到 SR≥50% 的步数 **7.14 → 5.72**（×10⁸）；Flat/Beam 成功率持平但收敛略快。
- **参考精度门槛：** 对参考根位置加高斯噪声——约 **σ≤0.05 m** 仍可训，**>0.1 m** 崩溃；论证当前单目人–场景重建（VisualMimic / MeshMimic 等）全局误差常超该窗，而 EgoHTR 锚定 Aria SLAM + 稠密扫描可满足 foothold-critical 任务。
- **重定向栈：** 场景感知 retarget 基于 OmniRetarget、GMR、CoACD（项目页方法说明）。
- **真机：** beam / box-up 等原子技能在 G1 上部署演示。

**对 wiki 的映射：** [Locomotion](../../wiki/tasks/locomotion.md)、[Terrain Adaptation](../../wiki/concepts/terrain-adaptation.md)、[OmniRetarget](../../wiki/entities/paper-hrl-stack-03-omniretarget.md)、[RPL](../../wiki/entities/paper-rpl-robust-humanoid-perceptive-locomotion.md)、[VisualMimic](../../wiki/entities/paper-notebook-visualmimic.md)、[MeshMimic](../../wiki/entities/paper-notebook-meshmimic.md)。

## 摘录 5：HMR 基准与局限

- **基准（Table 4 节选）：** 外视 JOSH SR **57.2%** / Human3R SR **80.5%**（遮挡、运动模糊下失败）；EgoAllo 虽 SR 100% 但局部 MPJPE **161.1 mm**、PA-MPJPE **111.5 mm**（偏平地先验）；IMU poser 易时序漂移致不可物理交互。数据集可作 fine-tune 资源。
- **局限：** 规模尚不足以大规模预训练；仅静态环境、无关节物体；手部未并入身体模型；无事后联合人–场景优化；无特征环境 / 高加速机动可能失败。
- **开放边界（项目页核查，截至 2026-09-12 再确认）：** **Dataset** 已指向 HF [`leggedrobotics/egohtr`](https://huggingface.co/datasets/leggedrobotics/egohtr)；**Code (coming soon)**；GitHub org `egohtr` 仍仅站点仓 → 归类 **部分开源**（数据已发布，重建/训练管线待发布）。HF 归档见 [`sources/sites/egohtr-dataset-huggingface.md`](../sites/egohtr-dataset-huggingface.md)。

**对 wiki 的映射：** sites 归档与实体页「开源状态 / 源码运行时序图：不适用」。

## 2026-12-08 发布状态，以此覆盖上述 9 月历史记录

[作者公开仓归档](../repos/egohtr.md)确认重建、优化和重定向入口；HF 含单独 G1 包且需人工审批。源代码仓不包含论文完整 PPO 训练／部署链。

## 当前提炼状态

- [x] arXiv HTML / 项目页 / GitHub org 已对齐摘录
- [x] wiki 映射：`wiki/entities/paper-egohtr.md`（2026-07-21 新建；2026-07-27 加深评测数字；2026-09-12 HF 数据集发布再核查）
- [x] 开源边界写入 sites / wiki 局限（HF 数据集已发布；repos 仍无训练/重建代码 URL）
