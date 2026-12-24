---
type: entity
project_id: equipment-aware-wheeled-maneuvering
tags: [paper, humanoid, loco-manipulation, whole-body-control, rl, ppo, privileged-training, sim2real, domain-randomization, mujoco, unitree-g1, sutd]
status: complete
topic: [loco-manipulation, sim2real]
updated: 2026-12-24
arxiv: "2612.30814"
summary: "arXiv:2612.30814（SUTD）：面向轮椅与工业平板推车等非完整约束轮式设备，提出设备感知全身 RL（MuJoCo Warp 非对称 PPO）与单点椭球轮模 + 载荷比例库仑滚阻；部署仅需机器人本体与抓握输入，48 仿真条件主成功率 7.0%→70.0%，真机轮椅直行航向漂移降 91.9%，且转向收益零样本迁移至工业推车（Er 0.266→0.066）。"
original: ../../sources/papers/equipment_aware_wheeled_maneuvering_arxiv_2612_30814.md
sources:
  - ../../sources/papers/equipment_aware_wheeled_maneuvering_arxiv_2612_30814.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/ppo.md
  - ../concepts/whole-body-control.md
  - ../concepts/privileged-training.md
  - ../concepts/sim2real.md
  - ../concepts/domain-randomization.md
  - ./unitree-g1.md
  - ./mujoco.md
  - ./mujoco-warp.md
  - ./paper-loco-manip-161-109-falcon.md
  - ./paper-forpc-cart-pushing.md
  - ./paper-humanoid-rickshaw-pulling.md
  - ./paper-hulk-forceful-loco-manipulation.md
  - ./paper-haic.md
  - ./paper-bopi-belief-overlap-partial-inversion.md
  - ./paper-pushmimic.md
  - ./paper-hrl-stack-42-thor.md
---

# Equipment-Aware Whole-Body Learning：人形机器人非完整轮式设备操控（arXiv:2612.30814）

*Equipment-Aware Whole-Body Learning for Humanoid Maneuvering of Nonholonomic Wheeled Equipment*（[arXiv:2612.30814](https://arxiv.org/abs/2612.30814)，v1，2026-12-18，cs.RO）。作者 Mingyu Wu、Xueyan Oh、U-Xuan Tan（新加坡科技设计大学，SUTD）。

## 一句话定义

**通过仿真中的摩擦手—把交互、单点地面接触椭球轮模与载荷比例库仑滚阻，直接以设备速度跟踪奖励训练非对称 PPO 全身策略，使 Unitree G1 在无需设备运动反馈的情况下精确推行和转向轮椅与工业平板推车等非完整约束轮式设备。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PPO | Proximal Policy Optimization | 本文训练非对称 actor-critic 全身策略的强化学习算法 |
| FF | Kinematic Feedforward | 将设备目标速度经后轴几何偏置映射为机器人骨盆速度指令的运动学前馈（式 5） |
| MAE | Mean Absolute Error | 评测设备前向速度与偏航角速度跟踪精度的平均绝对误差 |
| SR | Success Rate | 仿真 48 条件全部满足跟踪阈值且无摔倒/长时间松手的回合成功率 |
| $E_r$ | Mean Absolute Turn-Ratio Error | 四类转向机动中 $\lvert \rho - 1 \rvert$ 的均值，$\rho$ 为实测与指令偏航角速度比 |
| PD | Proportional-Derivative Control | 将策略输出的 29 维关节位置偏移转为底层力矩跟踪 |
| MJWarp | MuJoCo Warp | 本文使用的 GPU 批量物理仿真后端（4096 并行环境训练） |

| 项目 | 信息 |
|------|------|
| **论文** | [arXiv:2612.30814](https://arxiv.org/abs/2612.30814)（v1，2026-12-18，9 页、4 图、4 表） |
| **作者** | Mingyu Wu, Xueyan Oh, U-Xuan Tan |
| **机构** | 新加坡科技设计大学（Singapore University of Technology and Design, SUTD） |
| **平台** | Unitree G1（29 关节位置控制 + 双灵巧手勾握）；轮椅（21.5 kg 空重）与工业平板推车 |
| **仿真器** | 训练：MuJoCo Warp（GPU，4096 环境）；评测：CPU MuJoCo |
| **开源状态** | **未开源**（截至 2026-12-24，arXiv v1 摘要/HTML/PDF 与公开检索均未见官方项目页、代码仓库或发布声明） |

## 为什么重要

- **设备级误差才是窄空间通行的关键：** 轮椅与工业平板推车由固定后轴约束横向运动，转向时推把随偏航横移；只测机器人自身速度或任务完成率，容易掩盖直行漂移、左/右弧转向不对称与重载欠转向。
- **把接触与滚阻从「启发式阻尼」拉回可验证消融：** 常见的双轮缘接触圆柱体在偏航时会产生反向滑动摩擦偶力矩，与速度成正比的关节阻尼又会让空车偏重、重载偏轻；本文用受控消融定量揭示轮模选择如何扭曲策略学到的转向补偿。
- **部署观测极简：** 与需要车载 IMU、AprilTag 或显式力传感器的方法不同，本文部署策略仅吃机器人本体感知、配置手距与操作员目标速度，且能直接挂接 ROS 2 Nav2。

## 流程总览

以下主干流程图依据论文 Fig. 2 与 Sec. III–V 绘制，展示非完整设备建模、非对称 PPO 训练、机器人侧部署与 Nav2 航点集成的完整信号流：

```mermaid
flowchart TB
  subgraph SIM["仿真训练（MuJoCo Warp · 4096 环境 · 50 Hz）"]
    W["轮-地模型<br/>薄椭球单点接触 + 载荷比例库仑滚阻"]
    H["摩擦手-把交互<br/>勾握 / 无预设附着规则"]
    D["设备与载荷采样<br/>30% 轮椅 / 70% 平板车 · 0-150 kg"]
    W --> ENV["物理交互环境"]
    H --> ENV
    D --> ENV
    ENV -->|"特权状态（位姿 / 速度 / 载荷 / 手接触力）"| CRITIC["Critic（5×144 维 · 512-256-128 ELU）"]
    ENV -->|"设备速度跟踪奖励 R_lin, R_ang（共 35 项）"| PPO["非对称 PPO（36k 迭代 · 3 阶段）"]
    CRITIC --> PPO
  end

  CMD["设备目标速度 (u_cmd, r_cmd)"] --> ACTOR["Actor（5×108 维 · 512-256-128 ELU）"]
  PROP["机器人本体 + 沿把FK位置 + 手距 + 闭合度 + 操作员标志"] --> ACTOR
  ACTOR -->|"31 维动作：29 关节偏移 + 2 闭合速率"| ENV
  PPO -.->|"更新权重"| ACTOR

  subgraph REAL["真机部署（Unitree G1 · 无设备运动反馈）"]
    NAV["脚本指令 / ROS 2 Nav2（SLAM 预建图）"] --> CMD_R["设备目标速度 + 加速度限幅"]
    CMD_R --> A_DEP["部署 Actor（50 Hz · 独立闭合模块）"]
    SENS_R["本体感知 + 配置手距（0.42 m / 0.48 m）"] --> A_DEP
    A_DEP --> G1["Unitree G1 勾握操控轮椅 / 推车"]
  end

  ACTOR -.->|"零样本迁移"| A_DEP
```

## 核心原理

### 1. 非完整约束与推把运动学（Sec. III-A，式 1）

考虑两只共轴固定后轮 + 两只前方万向脚轮 + 后方推把的刚体平台。在以轴前 $d$ 处 $O_c$ 为原点的车体坐标系 $\mathcal{F}_C$ 中，无侧滑约束要求后轴中点 $A$ 横向速度为零：

$$v_A = v - r d = 0 \implies v = r d \qquad (1)$$

转向必须由机器人在后轴后方 $\ell$ 处的推把施加偏航力矩：外侧手掌向前推、内侧弯曲手指往回拉，同时提供侧向力并随原地转向以 $-r\ell$ 横移的推把迈步。

### 2. 手—把摩擦接触（Sec. IV-A）

每只手在推把上形成勾握（hook grasp）：推依靠手掌，拉依靠弯曲手指与摩擦，因此内侧拉力受手指闭合度与摩擦限制。仿真**不加固定附着或预设滑动规则**，把手可真实滑脱。在 25 mm 推把的仿真抓握台架中，测得保持上限为：推力 $\ge 400$ N（测试上限）、拉力 160 N、绕把轴力矩 0.5 N·m。训练中随机化手—把摩擦 $\mu \in [0.5, 1.2]$、把径 15–35 mm 与手指力矩上限。

### 3. 单点椭球轮模与载荷比例库仑滚阻（Sec. IV-B，式 2）

- **为何弃用刚体圆柱：** MuJoCo 中圆柱与平面产生两个离散轮缘接触点；偏航时两点滚动方向线速度不同，反向滑动产生阻碍偏航的摩擦偶力矩，导致策略在训练中学会「过量补偿转向阻力」。本文改用薄椭球体实现**单点地面接触**，消除双点反向偶力矩（已知简化：不建模真实轮胎接地印迹的扭转搓擦）。
- **为何弃用单纯关节阻尼：** 改用静轮载 $W_i$ 驱动的库仑滚阻：

$$\tau_{\mathrm{rr},i} = C_{\mathrm{rr}}\, W_i\, R_i \qquad (2)$$

其中 $C_{\mathrm{rr}} \sim U(0.008, 0.03)$（标称 0.015），并保留每轮 $0.5\ \mathrm{N\cdot s/m}$ 的轴承粘性项。对比基线的速度比例关节阻尼在 0.4 m/s 下等于空轮椅标称 $C_{\mathrm{rr}}W$ 的 **3.85 倍**、150 kg 载荷下的 **0.33 倍**，系统性地扭曲了空车与重载时的推行手感。

### 4. 非对称 PPO、观测与奖励（Sec. IV-C/D，式 3–4）

- **Actor / Critic：** 均为 512–256–128 ELU MLP。Actor 输入 5 帧 × 108 维（骨盆角速度、投影重力、指令、29 关节位置与速度、上一动作、grip/hand side 标志、沿把 FK 位置、可用手距、双指闭合度），**无**设备位姿/速度、载荷、接触力与附着标志。Critic 输入 5 帧 × 144 维特权信息。
- **动作：** 31 维（29 关节位置偏移 PD 目标 + 2 闭合速率），50 Hz。*Learned grasp closure* 允许闭合速率限幅 $1.2\ \mathrm{s}^{-1}$；*fixed grasp closure* 将手指命令恒定置于闭合位（仍允许摩擦滑脱）。
- **核心追踪奖励：**

$$R_{\mathrm{lin}} = 1.5\exp\!\left(-\frac{e_u^2 + v^2}{\sigma_u^2}\right) - 0.5\left(|e_u| + |v|\right), \quad R_{\mathrm{ang}} = 1.8\exp\!\left(-\frac{e_r^2}{\sigma_r^2}\right) - 0.2|e_r| \qquad (3,4)$$

其中 $e_u = u^{\mathrm{cmd}} - u$、$e_r = r^{\mathrm{cmd}} - r$，$\sigma_u = 0.25$ m/s、$\sigma_r = 0.25$ rad/s。作者特别提醒：直接惩罚 $O_c$ 处侧速 $v$ 可能与转向命令产生冲突（因式 1 给出 $v=rd$）。全部奖励含 35 项活跃分量（附着塑形、防滑、防倾覆、加速度与步态正则等）。
- **训练分布与三阶段课程：** 30% 世界为轮椅（后轮半径 0.25–0.31 m，载荷 0–80 kg），其余为通用平板车（0.08–0.31 m）；载荷 0–150 kg 偏向轻载（中位数约 50 kg），非轮椅世界 15% 为 80–150 kg 重载转向世界。同时混入无车行走、单手推与强制松手后重抓。36k 迭代分三段：0–20k 基础、20k–28k 固定低学习率与策略噪声退火、28k–36k 扰动阶段（追加 1 策略步动作延迟、小指令及水平地面等效坡度水平力）。随机化包含足地摩擦 0.4–1.0、轮摩擦 0.5–1.4、0–5×4 ms 执行器延迟与外力推扰。

## 工程实践

- **部署接口与安全守卫：** 真机由操作员初始化抓握，独立模块保持手指闭合；轮椅手距输入 0.42 m、推车 0.48 m，控制频率 50 Hz。运行时加速度限幅：加速 0.20 m/s² / 0.40 rad/s²，减速 0.40 m/s² / 0.60 rad/s²；两个学习策略共用 grip 确认、指令超时、手滑保持与锁存急停。
- **运动学前馈基线（FF，式 5）：** 外部基线（Unitree 厂商、FALCON）均经几何偏置映射 $(v_x^b, v_y^b, \omega^b) = (v^e - \omega^e y_P, -\omega^e L, \omega^e)$ 驱动，本文策略则直接接收设备速度指令、无需该映射。
- **真机评测传感链：** 外部测量仅用于打分、不回传策略——在设备上安装 Apple iPhone Air（phyphox 以 100 Hz 采陀螺仪偏航角速度），用 G1 头部 Livox MID-360 3D LiDAR 估稳态前向速度与定性轨迹（前向投影 0.74 m）。
- **复现缺口：** 论文未给出 35 项奖励权重、PPO 超参表与训练硬件耗时；如要复现需在 [MuJoCo Warp](./mujoco-warp.md) 上自行搭建参数化轮椅/推车资产与薄椭球单点接触。

### 源码运行时序图

**不适用**：截至 2026-12-24，经核查 arXiv:2612.30814v1 摘要页、HTML 全文、PDF 内嵌 URI 及公开检索，本项目未发布官方项目页或可运行代码仓库，亦无后续开源承诺（注：检索中出现的 `exodyn-robot.github.io` 与 `rdu-agent.github.io` 均属其他无关论文）。

## 实验与评测

### 1. 仿真控制器对比（表 I，48 条件 = 2 平台 × 4 载荷 {0, 40, 80, 150 kg} × 6 机动）

| 方法 | 线 MAE (m/s) ↓ | 角 MAE (rad/s) ↓ | $E_r$ ↓ | SR (0.10) ↑ | SR (0.15) ↑ |
|------|---:|---:|---:|---:|---:|
| Unitree vendor controller | 0.175 | 0.312 | 1.003 | 1.9% | 6.5% |
| Unitree vendor controller + FF | 0.176 | 0.260 | 0.810 | 1.8% | 7.6% |
| FALCON | 0.152 | 0.303 | 0.911 | 3.5% | 6.2% |
| FALCON + FF | 0.148 | 0.177 | 0.433 | 7.0% | 18.7% |
| **Proposed method (36k)** | **0.063** | **0.062** | **0.140** | **70.0%** | **87.5%** |

### 2. 轮模消融（表 II，48 仿真条件）

| 预算 / 闭合方式 | 轮接触几何 | 滚阻定律 | 线 MAE ↓ | 角 MAE ↓ | $E_r$ ↓ | SR (0.10) ↑ | SR (0.15) ↑ |
|---|---|---|---:|---:|---:|---:|---:|
| 20k / learned | Cylinder | Viscous | 0.081 | 0.145 | 0.365 | 22.1% | 48.5% |
| 20k / learned | Cylinder | Load-proportional | **0.075** | 0.135 | 0.309 | 29.5% | 56.0% |
| 20k / learned | Single contact | Viscous | 0.077 | 0.092 | 0.224 | 45.5% | 71.3% |
| 20k / learned | Single contact | Load-proportional | 0.079 | **0.078** | **0.159** | **54.6%** | **79.8%** |
| 36k / fixed | Cylinder | Viscous | 0.076 | 0.084 | 0.202 | 50.5% | 76.2% |
| 36k / fixed | Single contact | Load-proportional | **0.063** | **0.062** | **0.140** | **70.0%** | **87.5%** |

### 3. 真机轮椅评测（表 III，0/20/40 kg 汇总，225 次试验）

| 方法 | 直行 $\lvert \Delta\theta \rvert$ (°) ↓ | 直行速度 (目标 0.30 m/s) | 左弧比 (目标 1) | 右弧比 | 左原地转 | 右原地转 | $E_r$ ↓ |
|------|---:|---:|---:|---:|---:|---:|---:|
| FALCON + FF | 72.4 | 0.156 | 1.13 | 0.38 | 0.99 | 0.62 | 0.304 |
| Cylinder-trained | 33.6 | 0.317 | 1.64 | 0.91 | 0.95 | 0.70 | 0.286 |
| **Proposed** | **5.9** | **0.285** | **1.01** | **0.97** | **0.93** | **0.92** | **0.069** |

- 40 kg 载荷下，FALCON + FF 仅达目标速度 **28%**（0.084 m/s）与右弧偏航率 **22%**；Proposed 达 **91%**（0.273 m/s）与 **89%**。
- 跨载荷平均，Proposed 将直行 $|\Delta\theta|$ 相对 FALCON + FF 降低 **91.9%**、相对 Cylinder-trained 降低 **82.5%**；$E_r$ 分别降低 **77.4%** 与 **75.9%**。

### 4. 工业平板推车零样本迁移（表 IV，未微调，仅改手距 0.48 m，100 次试验）

| 载荷 | 控制器 | 直行 $\Delta\theta$ (°) | $\lvert \Delta\theta \rvert$ (°) ↓ | Sway (°) ↓ | 左弧比 | 右弧比 | 左原地 | 右原地 | $E_r$ ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 kg | Cylinder-trained | +23.1 ± 2.9 | 23.1 | 0.82 | 1.64 | 1.14 | 1.26 | 0.93 | 0.284 |
| 0 kg | **Proposed** | −5.9 ± 1.8 | **5.9** | **0.62** | **1.05** | 1.14 | **1.03** | **1.00** | **0.058** |
| 40 kg | Cylinder-trained | +13.8 ± 3.7 | **13.8** | 0.78 | 1.54 | 1.04 | 1.25 | 0.85 | 0.249 |
| 40 kg | Proposed | −27.3 ± 2.6 | 27.3 | **0.65** | **0.88** | **0.99** | **0.88** | **0.98** | **0.074** |

- 平均转弯误差 $E_r$ 从 0.266 降至 **0.066**（约降 **75%**），Cylinder-trained 在轮椅和推车上均出现的**左弧明显过转**（1.54–1.67）在 Proposed 上被显著抑制。
- **初步 Nav2 演示（图 4）：** 在预建 SLAM 地图与机载定位下，Nav2 直接输出设备速度指令驱动 Proposed 策略（不改观测），载重 20 kg 轮椅行进约 **18.6 m** 弯道与直道走廊并停靠于目标点附近。

## 结论

**这篇论文最有价值的发现不是「又用 G1 推了轮椅」，而是把设备级航向/转向误差和仿真轮—地建模缺陷直接挂钩：单点椭球接触与载荷比例滚阻消除了圆柱轮在偏航时制造的虚假阻力，从而让转向精度在轮椅和零样本推车上同时改善约 75%。**

1. **只看前向速度会误判控制器可用性：** Cylinder-trained 的真机轮椅均速 0.317 m/s（看似贴近 0.30），但直行航向漂移高达 33.6°、左弧偏航比 1.64；部署评估必须单列 $|\Delta\theta|$、左右弧对称性与 $E_r$。
2. **几何前馈不能替代交互训练：** 给外部力自适应基线（FALCON）加上精确运动学前馈（FF），仿真主成功率仅从 3.5% 提到 7.0%，真机 40 kg 右弧仍只达 22%；设备动力学必须参与闭环训练。
3. **两个轮模改动中，单点接触贡献最大：** 在 20k 全因子消融里，从圆柱切换到单点接触把 SR(0.10) 从 22.1%→45.5%（粘性）或 29.5%→54.6%（载荷比例），载荷比例滚阻在此基础上再加约 9 个百分点并将 $E_r$ 从 0.224 压到 0.159。
4. **转向收益跨设备可迁移，直行零偏仍需复核：** 零样本迁移到工业推车时，Proposed 将 $E_r$ 压低约 75%，但 40 kg 直行漂移反而比 Cylinder-trained 更大（−27.3° vs +13.8°）；换车或换载时不能只验转向。
5. **工程落地的真实边界：** 策略无需车载传感器即可接 Nav2，但实验假设水平地面、无人乘坐、操作员先抓稳把手；落地医院/工厂还需补上自主抓握、避障、过门槛与有人乘坐工况的安全性验证。

## 与其他工作对比

| 工作 | 核心接口与建模差异 | 评测重心 |
|------|---|---|
| **本文（arXiv:2612.30814）** | 设备级速度命令输入、机器人本体部署；**单点椭球轮接触 + 载荷比例库仑滚阻** | 仿真 48 条件 + 真机轮椅/推车直行漂移与转向比率（$E_r$） |
| [FALCON](./paper-loco-manip-161-109-falcon.md) | 力自适应全身策略，跟踪机器人本体速度与抽象末端力；需额外运动学 FF 映射 | 抗扰与通用移动操作；本文实测其 +FF 在 40 kg 轮椅上显著欠转 |
| [ForPC](./paper-forpc-cart-pushing.md) | 冻结移动先验 + 残差策略，需头部 AprilTag 测相对车朝向与力隐变量推断 | 仿真车速 RMSE 与内力比；真机 30 kg 演示无实机对照表 |
| [Humanoid Rickshaw Pulling](./paper-humanoid-rickshaw-pulling.md) | 两轮人力车牵引，特权教师→历史条件学生蒸馏，mjlab 训练 | 重载质量扫描（最高 115 kg 总重）与 CoT 代理指标 |
| [HULK](./paper-hulk-forceful-loco-manipulation.md) | 载荷感知 MPC + 双 teacher 蒸馏 | 极限载重（推/拉手推车最高 300 kg）与抱持任务 |
| [HAIC](./paper-haic.md) | 动力学感知世界模型驱动的敏捷物交互 | 含 `push_wheelchair` / `push_cart` 等多任务交互 |
| [BOPI](./paper-bopi-belief-overlap-partial-inversion.md) | 围绕非完整约束购物车的目标中心流重规划 | 最终位姿误差与规划层约束处理 |
| [Thor](./paper-hrl-stack-42-thor.md) | 强接触环境下的全身反应策略，含约 75 kg 轮椅演示 | 接触适应与遥操作任务完成度 |

## 局限与风险

- **作者自述边界：** 硬件对比仅用一对匹配训练种子（单种子pair）；仅测空载（无人乘坐）、水平地面、操作员初始化抓握与脚本化指令；未覆盖台阶、门槛、自主抓握与避障；薄椭球轮模省略了真实轮胎接地印迹的扭转搓擦。
- **读者观察与风险：** ① 真机 36k 对比同时改了接触几何与滚阻定律，单因素贡献仅在 20k 仿真中拆解；② 20k（learned closure）与 36k（fixed closure）同时变更了闭合方式，不宜跨预算归因；③ 真机 FALCON+FF 使用自身管道、垂直握把绑带且未启用手滑保持，属于系统级而非严格受控的单变量对比；④ 40 kg 推车直行出现 −27.3° 偏航漂移，提醒实际部署可能仍需上层航向闭环（如 Nav2）；⑤ **未开源**且正文缺完整奖励权重与超参表，复现成本较高。

## 关联页面

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- [PPO（近端策略优化）](../methods/ppo.md)
- [Whole-Body Control](../concepts/whole-body-control.md)
- [特权训练（Privileged Training）](../concepts/privileged-training.md)
- [Sim2Real](../concepts/sim2real.md)
- [域随机化（Domain Randomization）](../concepts/domain-randomization.md)
- [Unitree G1](./unitree-g1.md)
- [MuJoCo](./mujoco.md)
- [MuJoCo Warp（MJWarp）](./mujoco-warp.md)
- [FALCON](./paper-loco-manip-161-109-falcon.md)
- [ForPC](./paper-forpc-cart-pushing.md)
- [Humanoid Rickshaw Pulling](./paper-humanoid-rickshaw-pulling.md)
- [HULK](./paper-hulk-forceful-loco-manipulation.md)
- [HAIC](./paper-haic.md)
- [BOPI](./paper-bopi-belief-overlap-partial-inversion.md)
- [PushMimic](./paper-pushmimic.md)
- [Thor](./paper-hrl-stack-42-thor.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)

## 参考来源

- [论文全文归档（arXiv:2612.30814v1）](../../sources/papers/equipment_aware_wheeled_maneuvering_arxiv_2612_30814.md)
- [arXiv:2612.30814 摘要页](https://arxiv.org/abs/2612.30814)
- [arXiv HTML v1](https://arxiv.org/html/2612.30814v1)
- [arXiv PDF v1](https://arxiv.org/pdf/2612.30814v1)

## 推荐继续阅读

- [arXiv PDF v1（含图 1–4 视觉对照）](https://arxiv.org/pdf/2612.30814v1)
- [MuJoCo Warp 官方仓库（论文训练后端）](https://github.com/google-deepmind/mujoco_warp)
- [ForPC：力感知人形全身推车](./paper-forpc-cart-pushing.md)
- [Humanoid Rickshaw Pulling：用 G1 牵引重载两轮车](./paper-humanoid-rickshaw-pulling.md)
