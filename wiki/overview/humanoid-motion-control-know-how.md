---
type: overview
tags: [humanoid, control, know-how, engineering, deployment]
status: complete
updated: 2026-12-21
original:
  - ../../sources/papers/kim_wbic_mpc_arxiv_1909_06586.md
  - ../../sources/papers/hwangbo_actuator_net_reading_arxiv_1901_08652_sysid1.md
  - ../../sources/papers/humanoid_locomotion_reading_arxiv_2303_03381.md
  - ../../sources/papers/dreamwaq_plus_arxiv_2409_19709.md
  - ../../sources/papers/learning_quiet_walking_aibo_arxiv_2502_10983.md
sources:
  - ../../sources/papers/kim_wbic_mpc_arxiv_1909_06586.md
  - ../../sources/papers/hwangbo_actuator_net_reading_arxiv_1901_08652_sysid1.md
  - ../../sources/papers/humanoid_locomotion_reading_arxiv_2303_03381.md
  - ../../sources/papers/dreamwaq_plus_arxiv_2409_19709.md
  - ../../sources/papers/learning_quiet_walking_aibo_arxiv_2502_10983.md
  - ../../sources/papers/sim2real.md
  - ../../sources/papers/whole_body_control.md
summary: "按故障现象排查供电、时间戳、状态估计、接触、控制与执行器；区分论文中的特定机型参数与真机验收门槛。"
---

# 人形机器人运动控制 Know-How：真机排障与复测 | Humanoid Motion Control Troubleshooting

## 一句话定义

真机一上负载就掉线、落脚时抖动或关节跟不上，先用同一时间轴上的日志缩小故障范围，再改控制器。本文是工程排查清单，不是参数规范，也不替代现场上机规程。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
| --- | --- | --- |
| IMU | Inertial Measurement Unit | 提供角速度和加速度 |
| MPC | Model Predictive Control | 滚动规划，如计算期望地面反力 |
| WBIC | Whole-Body Impulse Control | Kim 等使用反力参考协调全身控制 |
| PD | Proportional–Derivative | 依据位置、速度误差计算关节反馈 |
| BMS | Battery Management System | 记录电池状态与保护事件 |

## 为什么重要

同样是摔倒，可能先发生的是主控重启、传感延迟、接触误判或关节限流。先确认**哪个信号先异常**，比重新调一遍奖励或增益更容易定位问题。

## 工程实践：先看现象，再决定测什么

| 现象 | 第一轮看什么 | 容易误判的地方 |
| --- | --- | --- |
| 高负载时重启、掉线 | 把负载指令、母线电压、主控电源、驱动与 BMS 故障、主控重启记录放在同一时间轴 | 电池端电压不等于主控输入；先分清欠压、保护动作和通信中断，不先调控制参数 |
| 落脚瞬间振荡或打滑 | 同步记录原始 IMU、关节速度、触地信号和视频，核对零位、时间戳、足底和地面条件 | 传感器带宽、安装共振、接触阈值和滤波相位滞后都可能影响判断；力传感、脚底开关和编码器历史各有边界 |
| 仿真正常，真机只在高速或负载下跟不上 | 对齐目标与实测位置、速度，另记电流/估计力矩、限流与温度保护；先做受控回放 | 指令力矩不是实测输出；可能受速度相关的扭矩上限、延迟或热降额限制，不一定是增益太低 |
| 腿接近伸直时跳变 | 记录关节余量、任务雅可比最小奇异值、QP/IK 状态、速度与力矩饱和 | 接近任务奇异位形会恶化数值条件，但不一定力矩失控；保护余量和降级方案要按构型、接触与限位验证 |
| 持续运行后跟踪变差 | 对比冷机与热机：记录环境温度、实际负载、温度测点、持续时间、跟踪误差和降额事件 | 外壳测温不等于绕组温度；不能把未注明机型、测点和负载的数字当阈值 |

**复测顺序：** 确认防跌落措施、隔离区和急停，再从离地或受支撑的低能量测试开始；每次只改一个变量，用同一动作、负载和评分复测。记录采样率、指令更新率、硬件发送率、关节控制率和链路延迟，不用其中一个替代另一个。

```mermaid
flowchart TD
    A["出现故障：安全停机、保存日志"] --> B{"主控重启、掉线或驱动保护？"}
    B -->|"是"| P["先验供电、驱动与通信"]
    B -->|"否"| C{"观测先失真、过期或与视频不符？"}
    C -->|"是"| S["查时间戳、安装与接触估计"]
    C -->|"否"| D["查控制约束、执行器跟踪与热降额"]
    P --> E["固定条件，逐项低风险复测"]
    S --> E
    D --> E
```

## 核心原理：论文给了哪些可用的参照

| 一手资料与平台 | 原文能支持什么 | 不能据此推断什么 |
| --- | --- | --- |
| [Kim 等：WBIC + MPC](https://arxiv.org/abs/1909.06586)，Mini-Cheetah 四足 | 状态估计/WBIC 500 Hz、关节 PD 40 kHz；原文不同位置把 MPC 写作 30 或 40 Hz。式 (11) 对摩擦锥作线性近似；实验报告的峰值髋力矩为**指令**，超过执行器上限会被截断 | 不是人形推荐频率，也未给通用摩擦系数 |
| [Hwangbo 等：敏捷运动与执行器建模](https://arxiv.org/abs/1901.08652)，ANYmal 四足 | 用实机数据拟合执行器动态。重力方向给出姿态的两维约束，不给绝对航向；平地支撑时用腿运动学估计高度。作者推测关节历史帮助推断接触 | 不是“所有 IMU 只能测两个轴”，也不意味着所有任务都能去掉足底传感器 |
| [Radosavovic 等：真机人形强化学习](https://arxiv.org/abs/2303.03381)，Digit 人形 | 策略 50 Hz、关节 PD 1 kHz；策略输出 PD 位置目标与部分腿部增益，训练仿真用近似处理闭链机构 | 不是所有人形采用同一套增益；两个频率也不等于端到端时延 |
| [DreamWaQ++](https://arxiv.org/abs/2409.19709)，Go1 四足 | 本体观测 200 Hz、外感知 10 Hz，策略同感知编码器同步在 50 Hz 处理异步观测，位置目标交给 200 Hz PD；0–15 ms 为本体延迟随机化 | 不是人形或 Go1 的实测时延上限，也不是所有信号都按 200 Hz 控制 |
| [Watanabe 等：安静步行](https://arxiv.org/abs/2502.10983)，Sony aibo 四足 | 二值足底开关作为策略输入；移除此输入的消融没有学出可用步态 | 和 ANYmal 的观测设计不矛盾：任务、硬件与输入不同，不能直接类推传感器取舍 |

## 局限与风险

- 移除了旧版缺少机型与试验条件支撑的 48→40 V、15 分钟到 70°C、摩擦系数 0.4–0.6、固定滤波/奇异点余量建议。这些指标需从本机手册、标定和受控实测确定。
- 四足论文的控制架构可以作对照，参数不直接迁移到人形。本文没有给出新的硬件测试结果。

## 关联页面

- [人形机器人 RL 运动控制：身体系统栈视角](./humanoid-rl-motion-control-body-system-stack.md)
- [人形机器人电池与热管理指南](../queries/humanoid-battery-thermal-management.md)
- [野外机器人排障指南](../queries/field-robotics-troubleshooting.md)
- [Sim2Real 工程 Checklist](../queries/sim2real-checklist.md)
- [Sony aibo 安静步行](../entities/paper-learning-quiet-walking-aibo.md)

## 参考来源

- [Kim：WBIC + MPC 通读记录](../../sources/papers/kim_wbic_mpc_arxiv_1909_06586.md)
- [Hwangbo：执行器建模通读记录](../../sources/papers/hwangbo_actuator_net_reading_arxiv_1901_08652_sysid1.md)
- [Radosavovic：Digit 通读记录](../../sources/papers/humanoid_locomotion_reading_arxiv_2303_03381.md)
- [DreamWaQ++ 通读记录](../../sources/papers/dreamwaq_plus_arxiv_2409_19709.md)
- [Watanabe：aibo 通读记录](../../sources/papers/learning_quiet_walking_aibo_arxiv_2502_10983.md)
- 补充索引：[Sim2Real](../../sources/papers/sim2real.md)、[全身控制](../../sources/papers/whole_body_control.md)。

## 推荐继续阅读

只看人形上机的控制链，先读 [Digit 的 Sim-to-real transfer](https://arxiv.org/html/2303.03381)；排查异步感知，再读 [DreamWaQ++ 的实现细节](https://arxiv.org/html/2409.19709)。
