---
type: concept
tags: [vehicle-dynamics, tire-model, pacejka, friction-circle, car-racing, drifting]
status: complete
updated: 2026-11-30
related:
  - ../tasks/autonomous-car-racing.md
  - ./autonomous-drifting-control.md
  - ../comparisons/grip-racing-vs-drifting-control.md
  - ../entities/f1tenth-gym.md
  - ../entities/xcar-rlgpu.md
  - ../entities/barc.md
  - ../methods/model-predictive-control.md
  - ../../roadmap/depth-car-racing.md
sources:
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/papers/liniger_2015_mpcc_autonomous_racing.md
  - ../../sources/papers/goh_2018_marty_automated_drifting.md
  - ../../sources/papers/meijer_2024_nmpc_automated_drifting.md
original:
  - ../../sources/papers/betz_2022_autonomous_racing_survey.md
  - ../../sources/papers/liniger_2015_mpcc_autonomous_racing.md
  - ../../sources/papers/goh_2018_marty_automated_drifting.md
  - ../../sources/papers/meijer_2024_nmpc_automated_drifting.md
summary: "轮胎非线性摩擦圆与动态单车模型解释了赛车抓地过弯与漂移失稳/可控平衡点的共同物理根源：纵横向滑移角饱和后力矢量受 Kamm 摩擦圆耦合，超越峰值后斜率变负即出现不稳定过度转向漂移平衡分支。"
---

# 车辆轮胎动力学与摩擦圆（Vehicle & Tire Dynamics / Friction Circle）

**车辆轮胎动力学与摩擦圆** 是理解一切自主竞速（无论是严控小侧偏角的**抓地竞速**，还是故意推破附着峰值的**极限漂移**）的物理第一性原理：全部转向加减速都只能通过轮胎接地印痕处有限且纵横耦合的地面摩擦力实现。

## 一句话定义

> 单个车轮产生的纵向牵引/制动力 \(F_x\) 与侧向导向力 \(F_y\) 受 **Kamm 摩擦圆** \(\sqrt{F_x^2 + F_y^2} \le \mu F_z\) 联合限制，而轮胎侧向力随侧偏角 \(\alpha\) 在达到峰值后下降，由此内生出正常稳态过弯（抓地）与不稳定反打平衡点（漂移）两大物理分支。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Kamm Circle | Friction Circle / Ellipse | 描述单一车轮纵向力与侧向力最大可用总合力的约束包络 |
| MF | Magic Formula (Pacejka) | 工业与竞速标准半经验轮胎模型 \(D\sin(C\arctan(B\alpha - E(\dots)))\) |
| IWD | Individual Wheel Drive | 四轮独立驱动配置（如 `xcar-rlgpu` 中的联合滑移四轮模型） |
| CoG / CoM | Center of Gravity | 车辆质心；其高度决定制动/过弯时的前后左右垂直载荷转移 |
| \(\beta\) | Body Sideslip Angle | 车身重心速度方向与车头朝向角之差 \(\arctan(v_y / v_x)\) |

## 为什么重要

- **为什么运动学自行车（Pure Pursuit）在高速下立刻失灵？** 运动学假设车轮零侧滑；真实高速过弯必须产生显著侧偏角 \(\alpha\) 才能提供向心力，且在制动入弯、加速出弯时发生前/后与内/外侧车轮**垂直载荷转移**（Weight Transfer）。
- **解释一切“推头”与“甩尾”物理本质：** 当后轴纵向驱动需求 \(F_{xr}\) 变大时，根据 Kamm 摩擦圆，后轮剩余可用最大侧向力急剧缩水 \(\sqrt{(\mu F_z)^2 - F_{xr}^2}\)，从而人为触发可控过度转向（漂移）——这既是漂移甩尾起飘（kick-out）的原理，也是抓地竞速出弯给油过猛导致意外 Spin-out 的原因。

## 核心原理

```mermaid
flowchart TD
  Cmd["控制输入: 前轮转角 delta + 油门/制动 (轮速或力矩)"] --> Slip["计算前/后轮滑移率 kappa 与侧偏角 alpha"]
  Load["纵向/侧向加速度触发垂直载荷 Fz 转移"] --> Circle
  Slip --> Tire["Pacejka / Fiala 非线性轮胎力曲线"]
  Tire --> Circle{"Kamm 摩擦圆联合滑移缩放<br/>sqrt(Fx^2 + Fy^2) <= mu * Fz"}
  Circle -->|"小侧偏角 |alpha| < alpha_peak<br/>正向线性刚度区"| Grip["稳定抓地平衡点<br/>(适合 MPCC / TOPP-RA / 正常过弯)"]
  Circle -->|"后轮大滑移或 |alpha| > alpha_peak<br/>力斜率饱和/衰减区"| Drift["不稳定过度转向鞍点分支<br/>(需反打前轮 + 后轮推力角闭环稳定)"]
```

### 1. 动态单车（Dynamic Bicycle）与 4-IWD 状态方程

以质心速度 \((v_x, v_y)\) 与横摆角速度 \(r\) 描述平面 3-DoF 动力学（6 维位姿–速度状态 \([x, y, \phi, v_x, v_y, r]^\top\)）：
- 前后轮侧偏角分别近似为 \(\alpha_f \approx \delta - \arctan\frac{v_y + l_f r}{v_x}\)，\(\alpha_r \approx -\arctan\frac{v_y - l_r r}{v_x}\)；
- 经轮胎模型生成 \((F_{xf}, F_{yf}, F_{xr}, F_{yr})\)，再通过绕质心力矩平衡驱动横摆加速度 \(I_z \dot{r} = l_f (F_{yf}\cos\delta + F_{xf}\sin\delta) - l_r F_{yr}\)。在四轮独立驱动或需要研究左右轮速差分配的高保真模型（如 `xcar-rlgpu` `IWDCarDynamics.py`）中，扩展至四个独立车轮转矩平衡并显式计入每个车轮的纵–横向组合滑移。

### 2. Pacejka 魔术公式（Magic Formula）与 Fiala 模型对比

| 模型 | 关键表达与优势 | 竞速生态典型去处 |
|------|--------------|----------------|
| **Pacejka Magic Formula** | 系数 \((B, C, D, E)\) 精准拟合实测轮胎力上升段、峰值附着与峰后衰减斜率，支持纵横联合滑移（MF 5.2） | [MPCC](../../sources/papers/liniger_2015_mpcc_autonomous_racing.md)、[BMW NMPC 漂移](../../sources/papers/meijer_2024_nmpc_automated_drifting.md)、[xcar-rlgpu](../entities/xcar-rlgpu.md) |
| **Fiala 刷子轮胎模型** | 只需摩擦系数 \(\mu\) 与单一等效侧偏刚度 \(C_\alpha\)，存在闭式单调过渡分段且易于解析求逆 | [Stanford MARTY](../../sources/papers/goh_2018_marty_automated_drifting.md)（用于直接由期望力反算前轮反打转角） |
| **线性/Single-Track 简化** | `C_Sf, C_Sr` 加切换临界车速 `v_switch`（CommonRoad 单轨式） | [F1TENTH Gym](../entities/f1tenth-gym.md) 默认高效仿真与轻量化 MPC |

### 3. Liniger（2015）稳态平衡分叉图景

Liniger 等（OCAM 2015）求解定常车速、曲率与转角下的单车动力学平衡方程发现：对于同一条固定弯道曲率与油门条件，动力学方程同时存在**小侧偏角局部渐近稳定的正常转向平衡点**（抓地过弯），以及大侧偏角、前轮大角度反向转向对应的**开环不稳定过度转向平衡流形（鞍点）**——后者正是[自主漂移控制](./autonomous-drifting-control.md)中控制器全力要“走钢丝”般锁定的工作点。

## 工程实践

- **系统辨识先测什么后测什么？** 优先用稳态定圆绕桩实验（skidpad steady-state cornering）拟合有效摩擦峰值 \(\mu D\) 与前后载荷分布，再用加减速与蛇形绕桩拟合峰值前刚度参数 \(B, C\) 和转向伺服带宽（例如 F1TENTH 采用 `TunerCar` CMA-ES）。
- **防止高估数值刚度导致 ODE 步进发散：** Pacejka 模型与轮速积分方程在低速（\(v_x \to 0\)）下 \(1/v_x\) 会带来极高数值刚度，实车仿真中必须在滑移定义分母中加入平滑速度阈值（`v_min` 截断或线性化过渡区间）。
- **摩擦圆简化可用于凸规划：** 在 [TOPP-RA](../methods/time-optimal-path-parameterization.md) 离线算速度曲线时，可用八边形或十二边形内接线性锥近似 Kamm 摩擦圆，从而在保证凸线性规划（LP）实时求解下不超附着极限。

## 局限与风险

- **静态经验曲线无法捕捉轮胎热衰减与磨损：** 连续漂移数十秒后轮胎橡胶温度升高、表面熔融，有效 \(\mu\) 与刚度特性发生显著漂移。
- **沙石/冰雪路面不存在单峰干净摩擦曲线：** 越野泥沙表面前轮推堆（bulldozing effect）使阻力与侧向力不再服从纯铺装柏油路面对称 Pacejka 曲线，需要神经网络残差或非参数采样控制（如 AutoRally [MPPI](../methods/mppi.md)）。
- **单车模型忽略悬架俯仰与侧倾动态耦合：** 过快入弯重心瞬时前倾时，左右外侧载荷波动会提前诱发内侧车轮抬起与单轮抱死/空转。

## 关联页面

- [自主赛车竞速（任务页）](../tasks/autonomous-car-racing.md) — 上层完整竞速系统栈
- [自主漂移控制](./autonomous-drifting-control.md) — 如何靠控制律稳定本页揭示的不稳定过度转向平衡流形
- [抓地竞速 vs 漂移控制](../comparisons/grip-racing-vs-drifting-control.md) — 两类轮胎工况在控制结构与赛道表现上的系统对比
- [模型预测控制（MPC）](../methods/model-predictive-control.md) — 显式把摩擦圆和状态界写进在线优化
- [F1TENTH Gym](../entities/f1tenth-gym.md) / [xcar-rlgpu](../entities/xcar-rlgpu.md) — 含真实滑移/IWD 轮胎动力学的两大代表开源环境

## 参考来源

- [betz_2022_autonomous_racing_survey.md](../../sources/papers/betz_2022_autonomous_racing_survey.md) — Betz et al., *Autonomous Vehicles on the Edge* (IEEE OJ-ITS 2022)
- [liniger_2015_mpcc_autonomous_racing.md](../../sources/papers/liniger_2015_mpcc_autonomous_racing.md) — Liniger et al., *Optimization-Based Autonomous Racing* (OCAM 2015)
- [goh_2018_marty_automated_drifting.md](../../sources/papers/goh_2018_marty_automated_drifting.md) — Goh et al., *Automated Drifting Along Complex Trajectories* (AVEC 2018)
- [meijer_2024_nmpc_automated_drifting.md](../../sources/papers/meijer_2024_nmpc_automated_drifting.md) — Meijer et al., *NMPC for Automated Drifting* (arXiv:2405.10859)

## 推荐继续阅读

- [AI 竞速赛车纵深路线（depth-car-racing）](../../roadmap/depth-car-racing.md)
- Pacejka, H. B., *Tire and Vehicle Dynamics* (3rd ed.)
- Hindiyeh & Gerdes, *A Controller Framework for Autonomous Drifting: Design, Stability, and Experimental Validation* (ASME 2014)
