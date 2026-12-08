---
type: entity
tags: [paper, dataset, eth, stanford, berkeley, tum, humanoid, egocentric, 4d-reconstruction, human-motion, perceptive-locomotion, terrain, motion-retargeting, unitree-g1, smpl-x]
status: complete
updated: 2026-12-08
arxiv: "2607.13472"
venue: "CoRL 2026"
project_id: egohtr
project: https://egohtr.github.io/
code: https://github.com/leggedrobotics/egohtr
original:
  - ../../sources/papers/egohtr_arxiv_2607_13472.md
related:
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ./amass.md
  - ../tasks/locomotion.md
  - ../concepts/terrain-adaptation.md
  - ../concepts/motion-retargeting.md
  - ../methods/motion-retargeting-gmr.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ./paper-rpl-robust-humanoid-perceptive-locomotion.md
  - ./paper-notebook-visualmimic.md
  - ./paper-notebook-meshmimic.md
  - ./unitree-g1.md
  - ../concepts/motion-data-quality.md
sources:
  - ../../sources/papers/egohtr_arxiv_2607_13472.md
  - ../../sources/sites/egohtr-github-io.md
  - ../../sources/sites/egohtr-dataset-huggingface.md
  - ../../sources/repos/egohtr.md
summary: "EgoHTR（ETH×Stanford×Berkeley×TUM，CoRL 2026 / arXiv:2607.13472）：Aria+Rokoko+BLK2GO 采集 55 条 rough-terrain 场景对齐 4D 人体运动（~1.37 h / 150k 帧）；局部 MPJPE 73.2 mm、全局 W-MPJPE 151.3 mm；作者已发布重建与重定向代码；HF 有原始数据与 G1 重定向产物，下载需人工审批。"
---

# EgoHTR: Egocentric 4D Demonstrations of Human Terrain Traversal · 第一视角粗糙地形人–场景 4D 演示

**EgoHTR**（*EgoHTR: Egocentric 4D Demonstrations of Human Terrain Traversal*，arXiv:[2607.13472](https://arxiv.org/abs/2607.13472)，[项目页](https://egohtr.github.io)）由 **ETH Zürich** 联合 **Stanford、UC Berkeley、TU Munich** 提出：用可穿戴 egocentric 传感 + 便携 3D 扫描，在无结构粗糙地形上重建 **场景对齐** 的 4D 人体运动，填补「mimic 需要场景上下文、现有数据集偏平地/室内」的缺口，并在 Unitree G1 上验证感知 locomotion。

## 一句话定义

**面向 rough-terrain 的 egocentric 多传感器人–场景 4D 数据集与重建管线：厘米级场景对齐参考运动，服务 HMR 基准与人形感知穿越策略。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| EgoHTR | Egocentric Human-Terrain Reconstruction | 本文数据集与重建管线总称 |
| HPS | Human Pose and Shape | 人体姿态与体型估计；本文作重建精度基准 |
| SMPL-X | Skinned Multi-Person Linear Model eXpressive | 参数化人体模型；输出姿态/形状序列 |
| MPJPE | Mean Per Joint Position Error | 关节位置平均误差（局部精度） |
| RTE | Root Translation Error | 根平移误差；衡量全局漂移 |
| PPO | Proximal Policy Optimization | G1 感知 mimic 策略训练算法 |
| SLAM | Simultaneous Localization and Mapping | Aria 提供闭环轨迹以锚定身体 |
| G1 | Unitree G1 Humanoid | 下游感知 locomotion 真机平台 |

## 核心信息

| 字段 | 内容 |
|------|------|
| **机构** | 苏黎世联邦理工（ETH Zürich）；斯坦福大学（Stanford）；加州大学伯克利分校（UC Berkeley）；慕尼黑工业大学（TU Munich） |
| **会议 / arXiv** | **CoRL 2026** accepted；[2607.13472](https://arxiv.org/abs/2607.13472)（v1：2026-07-15；[v2](https://arxiv.org/abs/2607.13472v2)：2026-10-29） |
| **规模** | **7** 场景 / **8** 被试 / **55** 序列 / **1.37 h** / ~**150k** 帧 @ 30 fps |
| **传感** | Aria Gen.1 + Rokoko Pro II + Leica BLK2GO（可选第二 Aria / 固定相机） |
| **下游** | HMR / 4D human-scene 基准；Unitree G1 感知全身跟踪 |
| **发布状态（2026-12-08 核查）** | [公开重建与重定向仓](https://github.com/leggedrobotics/egohtr)；[HF 数据集](https://huggingface.co/datasets/leggedrobotics/egohtr) 需人工审批，另含 G1 重定向产物；本仓不是论文 PPO 训练与部署的完整发布 |

## 为什么重要

- **补 rough-terrain 人–场景数据缺口：** AMASS 等缺场景；PROX/RICH 偏室内；SLOPER4D 等偏结构化城市场景。EgoHTR 显式覆盖废墟、踏石、窄道、parkour 等高动态接触地形。
- **精度门槛有实证：** 根位置噪声消融表明 foothold-critical 任务约需 **≤5 cm** 级参考精度；>10 cm 训练崩溃——论证「单目重建不够、可穿戴+扫描有必要」。
- **采集管线可扩展：** 商用传感器组合、弃硬线 PPS，面向社区续采，而非一次性实验室 mocap。
- **与重定向栈衔接清晰：** Human2Robot 侧显式依赖 [OmniRetarget](./paper-hrl-stack-03-omniretarget.md)、[GMR](../methods/motion-retargeting-gmr.md)、CoACD。

## 数据集速查

| 维度 | EgoHTR |
|------|--------|
| **主体** | 人体（SMPL-X）+ **稠密场景 mesh/点云** |
| **表示** | 参数化身体 + ego/exo 视频/SLAM + 场景几何 + 可选 mocap GT |
| **任务侧重** | **粗糙地形穿越**、场景感知 mimic、4D 重建评测 |
| **预重定向** | 有人体参考，也有独立发布的 G1 重定向包；不要混用两者 |
| **许可 / 获取** | HF 标注 CC BY 4.0，并要求人工审批及遵守禁止再识别等数据条款 |
| **选型提示** | 要 **场景对齐 + rough terrain** 人演示 → 可下载 HF 数据；要最大人体分布仍选 [AMASS](./amass.md)；要已重定向 G1 locomotion 选 PHUMA |

## 核心原理

### 采集与重建

```mermaid
flowchart TB
  subgraph capture [采集]
    aria["Aria Gen.1\nego 视频 + SLAM"]
    suit["Rokoko Pro II\nIMU 全身"]
    scan["Leica BLK2GO\n场景扫描"]
    opt["可选: 第二 Aria / 固定相机"]
  end
  subgraph recon [三阶段重建]
    body["I Body: MoCap → SMPL-X\n旋转重定向 + IK"]
    time["II Temporal: 拍手同步\n跨传感器 < 60 ms"]
    space["III Spatial: Aria 锚定\nVGGT 粗对齐 + ICP"]
  end
  subgraph out [输出]
    seq["场景对齐 4D 序列\n~150k 帧"]
  end
  aria --> body
  suit --> body
  body --> time --> space
  scan --> space
  aria --> space
  space --> seq
  opt -.-> time
```

1. **Body：** 22 主关节 MoCap 映射到 SMPL-X；手/脸固定；形状 β 序列内恒定。
2. **Temporal：** 开场拍手对齐音频/IMU；序列 ≤5 min 控漂移。
3. **Spatial：** 头–眼镜静态平移把身体放入 Aria 世界系；再 ICP 配准到扫描场景世界系。

### 感知 locomotion 下游

- 按 clip 训独立专家（PPO）；观测含 yaw 对齐 **地形高度扫描**。
- 除姿态/末端跟踪奖励外，加 **时间脚接触奖励**，避免稀疏地形上「脚悬空却距离很小」的退化解。
- 参考精度：高斯噪声注入显示 **σ≈0.05 m** 可容忍，**>0.1 m** 不可训——与单目全局误差量级对照。

## 评测要点

| 维度 | 结果（论文报告） |
|------|------------------|
| **局部 HPS** | MPJPE **73.2 mm**；PA-MPJPE **54.3 mm**（mocap GT 子集；较 SLOPER4D 78.01 / 55.4 略优） |
| **全局 HPS** | W-MPJPE **151.3 mm**；WA-MPJPE **66.7 mm**；RTE **0.09%**（自称首个报告全局人–场景 HPS 的数据集之一） |
| **mimic 消融（Table 3）** | stepping stones：加脚接触奖励后 Max SR **67%→72%**，收敛步数 **7.14→5.72**（×10⁸）；Flat/Beam 成功率持平、收敛略快 |
| **参考噪声** | 根平移噪声 **>0.1 m** 使训练崩溃；约 **0.05 m** 仍可训 |
| **HMR 基准（v2 Table 5）** | 外视 JOSH SR **57.2%** / Human3R **80.5%**；EgoAllo 局部 MPJPE **161.1** / PA **111.5**（偏平地先验） |
| **真机** | Unitree G1 上 beam / box-up 等原子技能部署演示 |

## 结论

**Rough-terrain 人形 mimic 需要厘米级场景对齐的人–地形 4D 参考；单目全局误差常超 foothold 容忍窗，可穿戴+扫描管线有必要。**

1. **数据定位** — **55** 序列 / **1.37 h** / ~**150k** 帧，覆盖废墟/踏石/窄道/parkour；补 AMASS 无场景、PROX/RICH 偏室内的缺口。
2. **精度门槛** — 根平移噪声约 **≤0.05 m** 可训，**>0.1 m** 崩溃；对应 foothold-critical 约 **≤5 cm** 参考需求。
3. **重建三阶段** — MoCap→SMPL-X、拍手同步（<60 ms）、Aria 锚定 + ICP 到 BLK2GO 场景。
4. **局部/全局 HPS** — mocap GT 子集 MPJPE **73.2** / PA **54.3** mm；全局 W-MPJPE **151.3** / WA **66.7** mm、RTE **0.09%**。
5. **下游 mimic** — 高度图条件 PPO + 时间脚接触奖励（踏石 SR +5 pp、收敛更快）；G1 有 beam/box-up 等演示。
6. **发布范围** — 重建和重定向代码已公开；人体原始数据及 G1 重定向包已上架（需审批），不等于整个论文训练栈和部署权重已公开。

## 对比定位

| 对照 | EgoHTR 差异 |
|------|-------------|
| [AMASS](./amass.md) | AMASS 规模大但 **无场景**；EgoHTR 小但 **场景对齐 + rough terrain** |
| SLOPER4D / PROX / RICH | 偏城市场景或室内；EgoHTR 强调 **废墟/踏石/高动态** 与 egocentric 主传感 |
| [VisualMimic](./paper-notebook-visualmimic.md) / [MeshMimic](./paper-notebook-meshmimic.md) | 单目人–场景重建全局误差常超 foothold 容忍窗（>0.1 m）；EgoHTR 用 Aria SLAM + 扫描锚定厘米级 |
| [RPL](./paper-rpl-robust-humanoid-perceptive-locomotion.md) | RPL 侧重点是 **深度策略栈**；EgoHTR 是 **人演示数据与重建管线** |
| [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) | OmniRetarget 是 Human2Robot **重定向上游**；EgoHTR 消费其能力生成 G1 参考 |

## 源码运行时序图

[官方源码固定提交](https://github.com/leggedrobotics/egohtr/tree/55f6d48e7bfa645ffb9149449ff0ed7f220c3d15) 中，`scripts/generate.py` 创建 `PipelineConfig`、`EgoHTGPipeline` 和单序列 `SequenceContext`。即使缓存存在，生成入口仍初始化加载器和人体模型；只看已发布 G1 轨迹应优先用相应产物和可视化入口。README 中的多 Aria 示例写 `--multi`，固定源码明确注册的完整参数名是 `--multi_aria`。以下是静态源码核对，不是实际重建或上机记录。

```mermaid
sequenceDiagram
    participant CLI as scripts.generate
    participant P as EgoHTGPipeline.run
    participant G as 数据生成与优化
    participant R as EgoHTGRetargeter
    CLI->>P: 配置和序列路径
    P->>P: 加载 config.yaml、传感器及 SMPL-X
    opt 无缓存或要求重算
        P->>G: 生成同步序列 full_sequence.npz
    end
    opt 启用优化且需重算
        P->>G: 生成优化序列 full_opt_sequence.npz
    end
    opt 启用评测且有 MoCap 真值
        P->>G: 误差评测
    end
    opt 启用重定向
        P->>R: 载入同步序列；按需生成碰撞资产
        R-->>P: 重定向产物
    end
    opt 启用 Rerun
        P->>G: 可视化序列
    end
```

## 工程实践

| 项 | 建议 |
|----|------|
| **选型** | 需要 **人–地形耦合参考**（踏石/梁/废墟）时纳入候选；勿与纯人体 AMASS 混为一谈 |
| **精度预期** | 局部 MPJPE ~73 / PA ~54 mm；全局 W-MPJPE ~151 / WA ~67 mm、RTE ~0.09%（mocap GT 子集） |
| **上机路径** | 从 [HF 数据集](https://huggingface.co/datasets/leggedrobotics/egohtr) 选择 `retargeted/g1_gmr_isaaclab/` 下的轨迹与对应地形；与论文训练配置、地形观测和控制输入核对后再上机 |
| **下载策略** | HF 固定修订目录列出 55 个 G1 序列名；优先申请后按需读取轨迹与地形，不必先下载完整人体档案 |
| **关联实现** | [ORCS](./orcs.md) 提供独立的 EgoHTR → G1 / UMR 工作流，不能与作者重建代码或论文控制器等同 |

## 局限与风险

- **规模：** 1.37 h 适合基准与 fine-tune，不足以单独撑大规模 foundation 预训练。
- **场景假设：** 静态环境、无关节物体；手部跟踪未并入身体模型；无事后联合人–场景优化。
- **硬件失败模式：** 无特征环境、高加速机动可能击穿定位。
- **开放风险：** 重建／重定向源码已公开但固定提交根目录未见独立 LICENSE；HF 实际为人工审批，全库元数据存储约 1.05 TB（不是单序列下载量）。代码和数据都不能代替训练配置、传感器标定和真机验收。

## 关联页面

- [人形参考运动与操作数据集选型](../comparisons/humanoid-reference-motion-datasets.md) — 与 AMASS / PHUMA 等对照的 rough-terrain 缺口
- [AMASS](./amass.md) — 大规模无场景人体 MoCap 元库对照
- [Locomotion](../tasks/locomotion.md) — 感知穿越下游任务
- [Terrain Adaptation](../concepts/terrain-adaptation.md) — 地形适应概念层
- [Motion Retargeting](../concepts/motion-retargeting.md) / [GMR](../methods/motion-retargeting-gmr.md) — 人体→机器人映射
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) — 项目页声明的场景感知重定向上游
- [RPL](./paper-rpl-robust-humanoid-perceptive-locomotion.md) — 挑战地形感知 locomotion 对照
- [VisualMimic](./paper-notebook-visualmimic.md) / [MeshMimic](./paper-notebook-meshmimic.md) — 单目重建路径对照（全局误差常超 0.1 m 容忍窗）
- [Motion Data Quality](../concepts/motion-data-quality.md) — 接触/全局精度质量轴
- [Unitree G1](./unitree-g1.md) — 真机部署平台

## 参考来源

- [EgoHTR 官方代码归档](../../sources/repos/egohtr.md)
- [EgoHTR 论文摘录](../../sources/papers/egohtr_arxiv_2607_13472.md)
- [EgoHTR 项目页归档](../../sources/sites/egohtr-github-io.md)
- [EgoHTR 数据集 Hugging Face 归档](../../sources/sites/egohtr-dataset-huggingface.md)
- Brandes et al., *EgoHTR: Egocentric 4D Demonstrations of Human Terrain Traversal* — <https://arxiv.org/abs/2607.13472>
- 项目页：<https://egohtr.github.io>

## 推荐继续阅读

- 项目页方法与数据集浏览器：<https://egohtr.github.io>
- Hugging Face 数据集：<https://huggingface.co/datasets/leggedrobotics/egohtr>
- OmniRetarget（交互保留重定向）：<https://arxiv.org/abs/2509.26633>
- RPL（鲁棒人形感知 locomotion）：<https://arxiv.org/abs/2602.03002>
