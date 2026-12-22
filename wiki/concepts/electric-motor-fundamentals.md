---
type: concept
tags: [hardware, motor, actuators, bldc, pmsm, foc, embedded, selection]
status: complete
updated: 2026-12-22
related:
  - ../overview/humanoid-hardware-101-actuation-sensing-chain.md
  - ../overview/motor-drive-firmware-bus-protocols.md
  - ./field-oriented-control.md
  - ./motor-torque-speed-curve.md
  - ./motor-torque-current-curve.md
  - ../methods/pid-control.md
  - ../queries/humanoid-joint-motor-topology-selection.md
  - ../queries/actuator-drive-chain-selection-loop.md
original:
  - ../../sources/papers/modern_robotics_ch8_actuators.md
  - ../../sources/sites/simplefoc_documentation.md
sources:
  - ../../sources/papers/modern_robotics_ch8_actuators.md
  - ../../sources/sites/simplefoc_documentation.md
  - ../../sources/blogs/wechat_motor_concepts_faq_2026-10-01.md
summary: "电机 FAQ 式入门：反电动势与 TN 关系、有刷/BLDC/PMSM/异步/步进/伺服差异、FOC 与 V/F、三环与有感无感、额定与工作制、负载特性与惯量匹配及典型应用选型读法。"
---

# 电机基础概念（Electric Motor Fundamentals）

**电机**把电能换成机械转矩；机器人关节选型与控制读法，需要先分清 **机型（有刷/BLDC/PMSM/步进/伺服）**、**控制层（FOC/V/F/三环）** 与 **负载匹配（TN 曲线、惯量比、工作制）**，再对接 [FOC 底软](./field-oriented-control.md) 与 [总线控制语义](../overview/motor-drive-firmware-bus-protocols.md)。

## 一句话定义

通电导体在磁场中受安培力产生转矩；旋转时绕组切割磁通产生 **反电动势**，在磁通恒定时与转速成正比，共同决定 **电流、转速、转矩与功率** 的可用区间。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BLDC | Brushless DC Motor | 无刷直流，梯形反电势，常六步或 FOC 驱动 |
| PMSM | Permanent Magnet Synchronous Motor | 永磁同步，正弦反电势，适合 FOC 与伺服 |
| FOC | Field-Oriented Control | 磁场定向控制，$i_d/i_q$ 解耦转矩电流 |
| PWM | Pulse-Width Modulation | 脉宽调制调压/调流 |
| TN | Torque–Speed | 转矩–转速特性，含电压与电流限制 |
| RPM | Revolutions Per Minute | 每分钟转数，与角速度 $\omega$ 换算 |

## 为什么重要

- **人形/四足关节** 常见方案是 **永磁无刷 + 伺服驱动**（见 [Humanoid Hardware 101 电机节](../overview/humanoid-hardware-101-actuation-sensing-chain.md)）；误把 BLDC 方波机当理想力矩源会低估脉动与 [Sim2Real](./sim2real.md) 差距。
- **选型** 若只看额定功率而忽略 **峰值转矩、最高转速、惯量比与工作制**，会出现过热、加速不足或振荡。
- **控制分工**：上层 RL/MPC 输出位置或阻抗目标，底层仍依赖 **电流环 FOC** 与 [PID/阻抗](../methods/pid-control.md) 跟踪。

## 核心机制

### 反电动势与功率

- 反电动势 $E \propto \omega$；给定母线电压下决定 **空载最高转速**；启动瞬间 $E\approx0$，需 **限流**。
- 机械功率 $P=T\omega$；常用 $T \approx 9550\,P/n$（$P$ 为 kW，$n$ 为 rpm）。
- 直流等效电路中，$U = Ri + E + L\,di/dt$。当电流恒定时，电感项才消失，此时 $U = Ri + E$。给定电压下，反电动势越高，能用来维持电流的电压越少。
- 对同步电机，电角度的增量等于机械角度增量乘极对数 $p$。电频率为 $f$ 时，机械转速为 $60f/p$ rpm。

### 机型怎么选（压缩对照）

| 类型 | 换相/波形 | 何时考虑 |
|------|-----------|----------|
| 有刷 DC | 机械换向 | 极低成本、短寿命可接受（工具低端） |
| BLDC | 电子换向，梯形 EMF | 无人机桨、轮式底盘、成本敏感 BLDC |
| PMSM | 正弦 EMF + FOC | 工业机器人伺服、人形关节主流 |
| 异步电机 | 旋转磁场，转差 | 大功率风机水泵 + 变频器 |
| 步进 | 开环脉冲 | 3D 打印、轻载定位；**非**人形关节主选 |
| 伺服系统 | PMSM + 编码器 + 驱动器 | 高动态、宽调速、精确定位 |

现代商品常把「BLDC 硬件 + 正弦 FOC」混称；工程上应以 **反电势波形与控制策略** 为准，而非标签。

### 控制栈（与底软对齐）

```mermaid
flowchart LR
  subgraph outer["外环（运控）"]
    POS["位置目标与位置控制器"]
  end
  subgraph mid["速度环"]
    SPD["速度 PI"]
  end
  subgraph inner["电流环 FOC"]
    FOC["i_d / i_q PI → PWM"]
  end
  POS --> SPD --> FOC
```

- **[FOC](./field-oriented-control.md)**：在 dq 坐标系调节 $i_q$ 产转矩；机器人高性能关节默认路线。
- **V/F**：开环恒 $U/f$，适合异步风机类，**非**伺服关节主路径。
- **三环**：电流（最快）→ 速度 → 位置；带宽由内向外递减。
- **有感 / 无感**：零速满转矩、精定位 → 霍尔/编码器；高速、成本敏感 → 反电势或磁链观测（低速弱）。

## 工程实践

1. 先将同一时刻的负载转矩和转速配对。例如 2 N·m、300 rpm 对应 $2\times 300\times 2\pi/60\approx62.8$ W 机械输出。零速保持时机械功率为零，绕组仍可能持续发热。
2. 用减速比 $G=\omega_m/\omega_L$ 统一参考轴。理想刚性传动下，负载折算到电机侧为 $J_L/G^2$，转子折算到负载侧为 $G^2 J_m$。增大减速比可降低电机侧的负载惯量，却会提高关节侧感受到的转子惯量。
3. 把加速需求叠加到负载上，再查驱动电压、电流上限、连续区和允许峰值时长。惯量比没有跨所有控制器通用的合格线。

## 常见误区与局限

- **「伺服 = 某种电机型号」** — 伺服是 **电机 + 反馈 + 驱动器** 的系统概念。
- **「无刷 = 无感即可人形关节」** — 零速大转矩与精定位通常要有感反馈。
- **忽略反电动势** — 高速弱磁与母线电压上限由 $E$ 与逆变器能力共同决定（见 [TN 曲线](./motor-torque-speed-curve.md)）。

## 关联页面

- [Humanoid Hardware 101：电机/减速器/编码器](../overview/humanoid-hardware-101-actuation-sensing-chain.md) — 人形部件层结论
- [电机驱动器底软通信协议](../overview/motor-drive-firmware-bus-protocols.md) — MIT 紧凑帧与 CiA402 等 **L3 语义**
- [磁场定向控制 FOC](./field-oriented-control.md) — 电流环实现
- [人形关节电机拓扑选型](../queries/humanoid-joint-motor-topology-selection.md) — 减速比与 QDD 等纵深
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md) — 从电机到底软 FOC 的端到端链

## 推荐继续阅读

- 原文 FAQ（32 问）：[sources/blogs/wechat_motor_concepts_faq_2026-10-01.md](../../sources/blogs/wechat_motor_concepts_faq_2026-10-01.md)
- [SimpleFOC](../entities/simplefoc.md) — MCU 上复现 FOC 的原型路径

## 参考来源

电机模型、传动与控制依据[《Modern Robotics》§8.9、§11.8](../../sources/papers/modern_robotics_ch8_actuators.md) · [SimpleFOC 磁场定向与电流采样](../../sources/sites/simplefoc_documentation.md)

- [电机相关概念常识的原理（微信公众号）](../../sources/blogs/wechat_motor_concepts_faq_2026-10-01.md)
