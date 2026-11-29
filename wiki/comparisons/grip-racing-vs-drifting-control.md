---
type: comparison
tags: [car-racing, grip-racing, drifting, comparison, vehicle-dynamics, engineering-selection]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ../concepts/vehicle-tire-dynamics-friction-circle.md
  - ../concepts/autonomous-drifting-control.md
  - ../methods/time-optimal-path-parameterization.md
  - ../methods/mppi.md
  - ../entities/f1tenth-gym.md
  - ../entities/drift-drl.md
  - ../entities/paper-gt-sophy.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/papers/liniger_2015_mpcc_autonomous_racing.md
  - ../../sources/papers/goh_2018_marty_automated_drifting.md
  - ../../sources/papers/meijer_2024_nmpc_automated_drifting.md
  - ../../sources/papers/williams_2018_mppi_autorally.md
  - ../../sources/papers/cai_2020_drift_drl.md
original:
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/papers/liniger_2015_mpcc_autonomous_racing.md
  - ../../sources/papers/goh_2018_marty_automated_drifting.md
  - ../../sources/papers/meijer_2024_nmpc_automated_drifting.md
  - ../../sources/papers/williams_2018_mppi_autorally.md
  - ../../sources/papers/cai_2020_drift_drl.md
summary: "抓地竞速（不漂移）与极限漂移控制的系统对比：在高附着铺装赛道，不漂移贴着摩擦峰值前缘走小侧偏角路线（MPCC/LMPC）最快；但在松散泥沙、超急发卡弯与失稳极限救车域，漂移反打+后轮矢量推力能突破前轮转向极限并稳住不稳定平衡态。"
---

# 抓地竞速（不漂移）vs 漂移控制：赛道极限的物理分界与工程选型

自主赛车控制工程常面临一个核心问题：**竞速究竟应追求“全程尽量不滑移的纯净抓地线”，还是主动甩尾进入“大侧偏角漂移平衡态”？** 答案直接由轮胎摩擦力学分叉特征、路面材质分布以及赛道曲率共同决定——优秀的竞速栈必须同时理解并兼容这两个工况域（详见 [AI 竞速赛车纵深路线](../../roadmap/depth-car-racing.md)）。

## 一句话定义

> **抓地竞速（Grip）** 在轮胎力上升峰前 \(|\alpha| \lesssim 6^\circ\text{–}10^\circ\) 稳定区间精确压榨最大峰值抓地力以跑出铺装路面最快圈速；**漂移控制（Drift）** 则在轮胎饱和区以反打转向和后轮矢量推力锁住不稳定过度转向平衡（\(|\beta| \sim 20^\circ\text{–}45^\circ\)），制胜于松散非铺装面、超窄发卡弯及极端避撞救车。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPCC | Model Predictive Contouring Control | 抓地竞速典型 50 Hz 在线推进最优控制器 |
| LMPC | Learning Model Predictive Control | 通过历史可行圈构造安全集压榨抓地包络的方法 |
| TOPP-RA | Time-Optimal Path Parameterization by Reachability Analysis | 固定赛车线上的凸/线性约束最快速度剖面方法 |
| MARTY / NMPC-eq | Equilibrium-Based Drift Control | 借助稳定漂移流形解耦或均衡映射追踪控制大侧滑的代表架构 |
| MPPI | Model Predictive Path Integral | 无导数并行采样，无需预设模态即可在滑移地形平稳发车 |

## 为什么重要

- **防止技术路线踩坑：** 在F1/GT/F1TENTH 高附着干燥柏油赛道硬套“漂移优先”策略会额外损耗纵向推进功率并浪费轮胎峰值抓地力，圈速一定更慢；反之，在拉力赛沙土赛道或突发冰面用只认小侧滑的纯净 LQR/Pure Pursuit 会在失稳毫秒间原地旋转撞墙。
- **支撑下一代统一极限驾驶系统：** 如 **Liniger (2015) HRHC 动作库（95 条基元中显式混合 69 条抓地原语 + 26 条漂移原语）**、**SAC-APP（自主涌现漂移）** 与 **[GT Sophy](../entities/paper-gt-sophy.md)** 所示，最顶级的赛车 AI 并不强行割裂两者，而是在各自动力学最有利路段自然过渡切换。

## 核心原理

```mermaid
flowchart TB
  Cond{"工作条件与物理约束判断"} -->|"高附着柏油路面 (mu >= 0.8)<br/>中大曲率半径 · 追求 F1/F1TENTH 最快圈速"| Grip["抓地竞速模式 (不漂移)"]
  Cond -->|"松散泥沙/湿滑冰雪 · 超急发卡弯 ·<br/>障碍物骤现剧烈甩尾或失稳救车"| Drift["漂移控制模式 (主动反打过弯)"]
  Grip --> GStack["TOPP-RA / 最小曲率赛车线 + MPCC / LMPC<br/>目标: |beta| < 5-10 deg, 保持轮胎于峰前峰值侧向力"]
  Drift --> DStack["MARTY 解耦 / 平衡映射 NMPC / GPU MPPI / SAC<br/>目标: 镇定不稳定过度转向平衡, |beta| = 20-45 deg"]
  GStack <-.->|"轮胎意外突破附着峰值 -> 接管稳定<br/>完成过弯回正加速 -> 切回抓地出弯"| DStack
```

### 多维全面对比表

| 比较维度 | 抓地竞速（不漂移 Grip Racing） | 极限漂移控制（Drifting Control） |
|---------|-------------------------------|---------------------------------|
| **轮胎工作区域** | [Pacejka](../concepts/vehicle-tire-dynamics-friction-circle.md) 力曲线峰值前缘，维持近似无冗余滑动的高侧偏刚度 | 超越侧偏峰值区进入饱和/衰减段，纵横向强耦合（后轮高滑移率与大侧偏角共存） |
| **开环动力学性质** | **局部稳定**——小扰动下车身倾向自动回正 | **开环不稳定鞍点平衡**——撤除精确反馈后毫秒/百毫秒内即甩尾打转 |
| **转向与油门直觉耦合** | 前轮打弯指向内侧，控制与人类日常驾驶几何直观同向 | **反打转向（Countersteer）** + 大脚油门靠后轮推力角控制角速度与出弯半径 |
| **典型侧偏角包络** | 极小：\(|\beta| \approx 0^\circ\text{–}8^\circ\) | 极大：\(|\beta| \approx 20^\circ\text{–}45^\circ\)（MARTY 实测 `-40°`，`drift_drl` 高达 `45°`） |
| **高附着干燥柏油最快圈速** | **绝对最优**（动能散失最少，纵向牵引力与最大静态摩擦圆不因持续滑动而浪费） | **明显更慢**（持续轮胎能量耗散与出弯有效牵引加速降低） |
| **松散泥沙/极低摩擦与极急发卡弯** | 极易推头（前轮外推无法入弯）导致必须极大减速才能过弯 | **显著占优**——车头提前“借甩尾对准出弯直道”（如 AutoRally 砂土赛道、Gymkhana 绕桩） |
| **主流算法代表** | 最小时间 Raceline、[TOPP-RA](../methods/time-optimal-path-parameterization.md)、**MPCC**、**LMPC**、Pure Pursuit / LQR | Stanford **MARTY** 解耦律、**BMW 平衡映射 NMPC**、**MPPI**、[drift_drl](../entities/drift-drl.md) (SAC)、[xcar-rlgpu](../entities/xcar-rlgpu.md) |
| **执行器硬约束焦点** | 刹车峰值线性度、前轮转向速度、电调油门延迟 | **EPS 反向转向最大扭矩/极高转速（M3 揭示 ~30 Nm 瓶颈）** 与后轮宽范围扭矩/轮速响应 |

## 工程实践

1. **按赛道表面先定默认主线：** 竞速项目立项时，高附着柏油计时/场地赛（如 F1TENTH、FSD、IAC、GT7）一律以**不漂移抓地控制（MPCC / LMPC / QR-SAC）**为唯一基线，明确限制大侧偏角 \(\beta\)；仅在越野泥地、漂移赛、超低附着冰雪测试或碰撞失稳挽救层引入漂移控制。
2. **搭建“抓地为主 + 漂移兜底/切换”混合控制架构：**
   - **方法 A（动作原语混合）：** 效仿 Liniger HRHC 构建多工况轨迹库（稳态抓地原语 + 急转/救车漂移原语），按局部曲率与滑移率即时调度；
   - **方法 B（滑移无感采样或无模型 RL）：** 在统一奖励函数里**不禁止侧滑、只奖励最小完赛时间 + 不冲出赛道护栏**（如 GT Sophy、AutoRally MPPI、SAC-APP），让算法在柏油直弯自动走纯抓地路线，遇到极急湿滑或微侧滑切弯时自然借力半滑移进弯、出弯再顺滑回正；
   - **方法 C（安全护栏分界切换）：** 外环由抓地 NMPC 控制，当在线观测 \(|\beta|\) 或后轮侧偏角超过阈值（例如 \(>12^\circ\)）证明已进入不稳定甩尾分支时，平滑切交高鲁棒漂移稳定律救正车头再交回。

## 局限与风险

- **状态切换瞬间存在控制跳跃（Chattering / Bump Transition）：** 若人工硬切“抓地控制器 ↔ 漂移控制器”而未设计滑移率平滑过渡插值与积分器抗饱和（bumpless transfer），前轮转角会在零度附近剧烈往返跳变引发二度甩尾。
- **漂移平衡流形难以通用覆盖 4WD 与 FWD：** 严格意义上的高姿态可控持久大漂移主要面向后驱（RWD）或四轮独立可调矢量（IWD / AWD 偏后驱配比）底盘；强前驱车辆（FWD）只能手刹/搓刹短时诱导尾滑而无持续平衡推进能力。

## 关联页面

- [自主赛车竞速（任务页）](../tasks/autonomous-car-racing.md) — 竞速任务总入口
- [车辆轮胎动力学与摩擦圆](../concepts/vehicle-tire-dynamics-friction-circle.md) — 两类工况共享的轮胎力学分叉机制
- [自主漂移控制](../concepts/autonomous-drifting-control.md) — 深入右栏漂移控制器的工程实现细节
- [时间最优路径参数化](../methods/time-optimal-path-parameterization.md) — 左栏抓地最优速度曲线求解基石
- [MPPI](../methods/mppi.md) — 对不连续地形与高滑移高度包容的采样式控制器
- [GT Sophy](../entities/paper-gt-sophy.md) — 无显式模态划分仍习得真实过弯极限滑移边界的代表

## 参考来源

- [betz_2022_autonomous_racing_survey.md](../../sources/papers/betz_2022_autonomous_racing_survey.md) — Betz et al., IEEE OJ-ITS 2022
- [liniger_2015_mpcc_autonomous_racing.md](../../sources/papers/liniger_2015_mpcc_autonomous_racing.md) — Liniger et al., OCAM 2015
- [goh_2018_marty_automated_drifting.md](../../sources/papers/goh_2018_marty_automated_drifting.md) — Goh et al., AVEC 2018
- [meijer_2024_nmpc_automated_drifting.md](../../sources/papers/meijer_2024_nmpc_automated_drifting.md) — Meijer et al., arXiv:2405.10859
- [williams_2018_mppi_autorally.md](../../sources/papers/williams_2018_mppi_autorally.md) — Williams et al., IEEE T-RO 2018
- [cai_2020_drift_drl.md](../../sources/papers/cai_2020_drift_drl.md) — Cai et al., ICRA 2020

## 推荐继续阅读

- [AI 竞速赛车纵深路线（depth-car-racing）Stage 3 & Stage 4](../../roadmap/depth-car-racing.md)
- [F1TENTH Gym](../entities/f1tenth-gym.md) · [drift_drl](../entities/drift-drl.md) · [xcar-rlgpu](../entities/xcar-rlgpu.md)
