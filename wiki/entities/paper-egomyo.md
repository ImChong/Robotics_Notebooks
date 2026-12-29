---
type: entity
title: "EgoMyo：第一视角视频与腕部表面肌电联合物理手部状态估计基准"
project_id: egomyo
arxiv: "2611.34224"
project: "https://egomyo.github.io/"
code: "https://github.com/SunGL001/EgoMyo"
dataset: "https://huggingface.co/datasets/long2333/EgoMyo"
tags: [egocentric, semg, tactile-sensing, hand-pose-estimation, dataset, benchmark, tsinghua]
status: complete
updated: 2026-12-28
summary: "清华大学等发布的 EgoMyo（arXiv:2611.34224）联合第一视角视频与 18 通道腕部 sEMG 恢复 3D 手部姿态、接触与法向力（50 被试、33,989 trial、5.75M 帧、两次独立佩戴），并提出区域门控融合与接触支撑力场解码模型 MyoBridge；Cross-trial MPJPE 3.26 mm、区域力 MAE 0.86 N。代码与数据集已开源（仓库未声明 LICENSE）。"
original:
  - ../../sources/papers/egomyo_arxiv_2611_34224.md
  - ../../sources/sites/egomyo-github-io.md
  - ../../sources/repos/egomyo-sungl001.md
sources:
  - ../../sources/papers/egomyo_arxiv_2611_34224.md
  - ../../sources/sites/egomyo-github-io.md
  - ../../sources/repos/egomyo-sungl001.md
  - ../../sources/blogs/wechat-alphaist-dexterous-manipulation-2026-review-2026-12-23.md
related:
  - ./paper-fiber-optic-sensing-glove.md
  - ./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../../roadmap/depth-embodied-data.md
  - ../../roadmap/depth-contact-manipulation.md
---

# EgoMyo：第一视角视频与腕部表面肌电联合物理手部状态估计基准

## 一句话定义

**EgoMyo**（arXiv:2611.34224）是清华大学等团队构建的**裸手**物理手部状态估计基准，同步采集第一视角视频、18 通道腕部表面肌电（sEMG）以及注册到 MANO 网格表面的 3D 姿态、接触与法向力（50 被试、5.75M 帧、两次独立佩戴）；配套 **MyoBridge** 通过区域门控融合与接触支撑力场解码验证了两模态的互补性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| sEMG | Surface Electromyography | 腕部表面肌电信号（18 通道、2 kHz），反映肌肉发力驱动与刚度 |
| MoT | Mixture-of-Transformers | 共享注意力、模态专属前馈专家（FFN）的多模态骨干 |
| GME | Granularity-Matched Encoding | 粒度匹配编码：保留视觉空间 patch 与 sEMG 通道时序结构 |
| RGF | Region-Gated Fusion | 区域门控融合：7 个解剖区域 + 1 个全局状态各自调节 sEMG 残差权重 |
| RSD / CSFF | Region-to-Surface Decoding / Contact-Supported Force Field | 将区域力幅严格限制并分配到预测接触顶点集合 |
| MPJPE / PVE | Mean Per-Joint / Per-Vertex Position Error | 腕部对齐后的 21 关节 / 778 顶点平均位置误差（mm） |

## 核心信息

| 项 | 详情 |
|---|---|
| 论文标题 | EgoMyo: Physical Hand State Estimation from Egocentric Video and Wrist Electromyography |
| 作者 | Guanglong Sun, Kanglei Zhou, Ziteng Wang, Nana Wang, Hengkai Tan, Xiaolong Liu, Hang Su, Yi Zhong, Jun Zhu |
| 机构 | Tsinghua University（清华大学）· GensPI Technology · AstrAlive Intelligence · Cortix AI |
| 版本 | arXiv:2611.34224v1（2026-11-25） |
| 项目页 | <https://egomyo.github.io/> |
| 代码 / 数据集 | [SunGL001/EgoMyo](https://github.com/SunGL001/EgoMyo)（未声明 LICENSE）· [long2333/EgoMyo](https://huggingface.co/datasets/long2333/EgoMyo)（100 hand packages / 33,989 trials） |
| 开源状态 | **已开源**（训练/评测代码、11 基线接口与数据集公开；WiLoR 权重与受许可限制的 MANO 文件需自行获取） |

## 为什么重要

在外观几乎相同的捏持或按压画面中，手部的接触状态与施力大小可能完全不同；而数据手套又会遮挡皮肤并改变真实触感。EgoMyo 首次把第一视角视觉、腕部 sEMG 与**裸手表面力/接触监督**统一到同一 MANO 网格并覆盖**两次独立重新佩戴**，定量回答了一个关键问题：**sEMG 到底在什么时候、哪根手指上能真正补足纯视觉的短板？**

## 流程总览

```mermaid
flowchart LR
  Vid["第一视角视频 (30 Hz)"] --> WiLoR["冻结 WiLoR ViT-H/16 token (13x1280)"]
  EMG["因果 18 通道 sEMG (2 kHz, 400 采样)"] --> TCN["因果 TCN + 通道嵌入 (InfoNCE 预对齐)"]
  WiLoR --> MoT["GME: Mixture-of-Transformers (共享注意力 + 独立 FFN)"]
  TCN --> MoT
  MoT --> RGF["RGF: 7 区域 + 1 全局状态, 独立 sigmoid 门控注入 sEMG 残差"]
  RGF --> Mesh["MANO 回归头 -> 21 关节 / 778 顶点"]
  Mesh --> Lift["RSD 顶点查询抬升 (位置编码 + 区域状态)"]
  RGF --> CSFF["CSFF: 区域力幅 = 区域接触门控 x softplus"]
  Lift --> CSFF
  CSFF --> Out["逐顶点接触 c(v) 与力 f(v) (非接触区推理严格为 0)"]
```

## 核心原理

### 1. EgoMyo 基准采集与三条受控发现

- **硬件配置：** 5 台 Astralive Cube 1.0 RGB 相机（1 侧前眼高第一视角 + 4 环绕，30 Hz，硬件同步 ≤10 ms）+ Cortix AI 18 通道腕部 sEMG 手环（2 kHz）+ Sensel Morph 平面压力板（105×185，30 Hz）。50 名右利手成人（另有 1 名因未标定峰值力离群被剔除），34 种构型（31 手指组合 + 3 掌面），每手两次独立佩戴。
- **三条发现（§4）：**
  1. **粒度互补：** 单模态下 sEMG 定位差（MPJPE 12.40 vs 视觉 7.39 mm、接触 F1 0.706 vs 0.843），但接触区力幅更准（5.33 vs 6.35 N，除下掌外全区域胜出）。
  2. **区域性互补：** 融合增益与视觉误差强相关（接触 $\rho=1.00, p=0.0004$；力 $\rho=0.93, p=0.007$），视觉最易错的中指与无名指受益最大。
  3. **接触支撑耦合：** 将力幅限制到预测接触支撑上，非接触区泄露（>0.1 N）从 **88.7% 骤降至 12.7%**（降 76.0 个百分点）；剩余泄露全部源于接触假阳性。

### 2. MyoBridge 三阶段建模

- **GME：** 视觉保留 WiLoR 空间 token，sEMG 由因果卷积/残差 TCN 编码（先仅用训练集以对称 InfoNCE 与视觉特征对齐预训练 20 epoch，温度 0.07），再送入 MoT。
- **RGF：** 池化双流特征映射为 7 区域 `{T, I, M, R, P, U, L}` + 1 全局状态，各自预测标量门控 $g_{t,r}$ 控制 sEMG 残差比例，并以 $0.9\tilde{h}+0.1\mathrm{LN}(\tilde{h})$ 稳定尺度。
- **RSD + CSFF：** 顶点查询从预测 MANO 网格出发，预测软接触概率 $\hat{c}_t(v)$ 与分配打分 $s_t(v)$；推理时低于 0.5 阈值的顶点力**严格置零**，并以同方差不确定性加权联合优化网格 $\ell_1$、区域力 $\ell_1$、接触 Dice 与区域内分布交叉熵四项损失。

## 实验与评测

### 1. 主结果对照（表 2，3 种子均值±SD）

| 协议 | 方法 | MPJPE ↓ (mm) | PVE ↓ (mm) | 区域接触 F1 ↑ | 区域力 MAE ↓ (N) | 表面接触 F1 ↑ | 顶点力 MAE ↓ (N) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Cross-trial** | WiLoR（仅视觉） | 6.16 | 6.15 | 0.87 | 1.71 | 0.79 | 0.37 |
| | MoT（V+E） | 6.51 | 6.43 | 0.92 | 1.41 | 0.84 | 0.31 |
| | HBridge（V+E） | 5.42 | 5.36 | 0.94 | 1.06 | 0.87 | **0.28** |
| | **MyoBridge** | **3.26±0.03** | **3.30±0.03** | **0.95** | **0.86±0.01** | **0.88** | 0.29 |
| **Cross-session** | MoT（V+E） | 10.69 | 10.49 | 0.71 | 2.46 | 0.62 | 0.40 |
| | HBridge（V+E） | 10.79 | 10.57 | 0.71 | 2.29 | 0.60 | 0.40 |
| | **MyoBridge** | **5.35±0.02** | **5.33±0.02** | **0.87** | **1.59±0.02** | **0.78** | **0.38** |
| **Cross-subject** | MoT（V+E） | 14.41 | 14.17 | 0.63 | 3.26 | 0.55 | **0.46** |
| | HBridge（V+E） | 14.47 | 14.23 | 0.62 | 3.08 | 0.53 | **0.46** |
| | **MyoBridge** | **7.84±0.10** | **7.81±0.10** | **0.83** | **2.44±0.04** | **0.74** | 0.47 |

### 2. 消融与时序稳定性

- **核心模块消融（表 5，Cross-trial）：** 完整 MyoBridge 为 `3.26 mm / 0.86 N`；去掉 sEMG → `5.73 mm / 1.93 N`；去掉视频 → `12.70 mm / 1.72 N`；去掉 GME → `3.83 mm / 1.06 N`；去掉 RGF → `4.31 mm / 1.02 N`；去掉 RSD（直出力头）→ `3.44 mm / 1.09 N`。
- **时序稳定性（表 6，120 TEST trial）：** 接触段 F1 **0.857**（WiLoR 0.659、HBridge 0.728），力起始误差 **105 ms**（WiLoR 827 ms、EMGFormer 219 ms、HBridge 125 ms）。
- **计算成本（表 3）：** 总参数 648.69 M（含冻结 WiLoR），可训练 **9.41 M**，解码头 0.712 GFLOPs / 0.0284 ms/帧（批量、不含视觉编码）。

## 结论

**EgoMyo 用受控实验证明视觉定“哪里碰”、sEMG 定“用多大劲”，而区域门控融合与接触支撑约束把这种互补性稳定转化成了跨佩戴、跨被试的几何与力觉增益。**

1. **sEMG 增益高度局部且依赖接触支撑** — 融合最显著改善视觉盲区/易错指（中指/无名指），把非接触区力泄露压低 76 个百分点。
2. **跨佩戴/跨被试依然领先但绝对误差放大** — Cross-session MPJPE 从 3.26 升至 5.35 mm，Cross-subject 升至 7.84 mm，表面仍存在显著佩戴偏移与个体差异。
3. **区域力优不等同顶点力最优** — MyoBridge 在区域力 MAE 大幅领先，但顶点力 MAE（0.29 / 0.47 N）仍略逊 HBridge（0.28 / 0.46 N），接触内部分配仍是独立难点。
4. **注意实验场景边界** — 全部采集是**桌面平面裸手按压（配被动腕托）**，没有抓握、曲面物体或切向剪切力，不能直接外推为任意野外灵巧操作感知已解决。
5. **注意代码与论文细节差异** — `build_model()` 实际将 sEMG 编码器实例化为 `NoFeatureGate` 并使用 `PoolRouting`；公开冻结划分仅含 Cross-trial。

## 源码运行时序图

以下时序图严格对齐开源仓库 [SunGL001/EgoMyo](https://github.com/SunGL001/EgoMyo) 的实际脚本与 `myobridge/model.py` 实现：

```mermaid
sequenceDiagram
  autonumber
  actor User as 开发者 / 研究者
  participant Prep as scripts/prepare_targets.py & prepare_mano.py
  participant Feat as scripts/extract_wilor_from_video.py & compute_normalization.py
  participant Train as scripts/train.py
  participant Model as myobridge/model.py (MyoBridge)
  participant Eval as scripts/evaluate.py

  User->>Prep: 原始 tar 包 + membership.json + MANO_RIGHT.pkl
  Prep-->>User: targets/*.npz, anatomical_partition.npz, assets/mano_buffers.npz
  User->>Feat: 提取冻结 WiLoR token 并仅用 TRAIN 拟合 sEMG 归一化
  Feat-->>User: features/wilor/*.npy + normalization-cross_trial.json
  User->>Train: --protocol cross_trial --visual wilor --epochs 20
  Train->>Model: build_model() -> NoFeatureGate + PoolRouting + MANO
  loop 每个 batch (TrialBlockBatches)
    Train->>Model: forward(emg, is_left, wtok)
    Model->>Model: project_visual -> encoder (MoT+TCN) -> router (PoolRouting)
    Model->>Model: pose + forward_mano -> lifting -> field (CSFF)
    Model-->>Train: mesh, joints, regional/vertex contact & force
  end
  Train-->>User: runs/.../checkpoint.pt (不含授权 MANO buffer)
  User->>Eval: 加载最终 checkpoint 评测 TEST 划分
  Eval->>Model: inference_mode forward(emg, is_left, wtok)
  Eval-->>User: test_metrics.json (MPJPE/PVE, F1, MAE)
```

复现关键路径为：`prepare_targets.py` → `extract_wilor_from_video.py` → `compute_normalization.py` → `validate_dataset.py` → `train.py` → `evaluate.py`；公开基线通过 `python -m baselines.run` 共用同一套划分与指标。

## 工程实践

- **防泄漏规范：** 必须单独运行 `scripts/compute_normalization.py`，确保 sEMG 归一化与 InfoNCE 预对齐**仅使用当前协议的 TRAIN 划分**；时间窗禁止跨越 trial 边界。
- **外部授权依赖：** 仓库与 checkpoint 均不包含 `MANO_RIGHT.pkl` 与 WiLoR 权重，复现前需按 README 分别获取。
- **开源状态：** **已开源**（代码 [SunGL001/EgoMyo](https://github.com/SunGL001/EgoMyo)，数据 [long2333/EgoMyo](https://huggingface.co/datasets/long2333/EgoMyo)）；GitHub 未声明 LICENSE。

## 局限与风险

1. **仅限平面裸手按压：** 无自由抓握、曲面物体或切向剪切力；被动腕托也减少了手臂支撑肌群干扰。
2. **力值未经独立载荷标定：** Sensel 压力经厂商 SDK 转换为估算牛顿（README 再次声明仅分发修正后的 `pressure2`），存在系统转换偏差。
3. **跨佩戴/跨被试划分未随公开 `splits.json` 冻结：** 公开仓库默认仅提供 `cross_trial` 划分（13,599 / 6,800 / 13,590 trial），另两协议需自备元数据与划分。
4. **许可条款缺失：** GitHub API 显示无 LICENSE 文件，商用前须向作者确认。

## 与其他工作对比

| 维度 | EgoMyo（清华等） | [Fiber Optic Sensing Glove](./paper-fiber-optic-sensing-glove.md)（Meta） | [EgoScale](./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md)（NVIDIA） |
|---|---|---|---|
| 传感模态 | 裸手 + 第一视角 RGB + 18 通道腕部 sEMG | 穿戴多芯 FBG 光纤手套 | 第一视角人类视频（无力/肌电） |
| 恢复目标 | 3D 姿态 + 表面接触 + 法向力 | 全手 3D 骨架姿态（无力/触觉） | 22-DoF 手部动作先验 / VLA 预训练 |
| 遮挡与漂移 | sEMG 补遮挡，但跨佩戴/被试有漂移 | 光学零漂移、抗铁磁与全遮挡 | 受严重手-物自遮挡影响 |
| 开源状态 | 代码 + 数据集均已开源（无 LICENSE） | 未公开代码 | 参考对应实体页 |

## 关联页面

- [Fiber Optic Sensing Glove](./paper-fiber-optic-sensing-glove.md) — 另一条抗遮挡手部采集路线（穿戴光纤 vs 裸手 sEMG）
- [EgoScale](./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) — 纯第一视角人类视频缩放路线
- [触觉传感](../concepts/tactile-sensing.md) · [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [模仿学习](../methods/imitation-learning.md) · [机器人操作](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：分别验收手部状态估计的离线表现和下游机器人操作的任务成功率。
- [具身数据纵深](../../roadmap/depth-embodied-data.md) · [接触丰富操作纵深](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [EgoMyo 原文全文核对（arXiv:2611.34224v1）](../../sources/papers/egomyo_arxiv_2611_34224.md)
- [EgoMyo 官方项目页核查](../../sources/sites/egomyo-github-io.md)
- [SunGL001/EgoMyo 源码核查](../../sources/repos/egomyo-sungl001.md)
- [Alphaist Partners 灵巧操作 2026 年度回顾](../../sources/blogs/wechat-alphaist-dexterous-manipulation-2026-review-2026-12-23.md)

## 推荐继续阅读

- [EgoMyo 官方项目页](https://egomyo.github.io/)
- [SunGL001/EgoMyo 代码仓库](https://github.com/SunGL001/EgoMyo)
- [EgoMyo 数据集（Hugging Face）](https://huggingface.co/datasets/long2333/EgoMyo)
