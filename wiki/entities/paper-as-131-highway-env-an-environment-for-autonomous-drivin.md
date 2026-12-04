---
type: entity
project_id: highway-env
project: https://highway-env.farama.org/
code: https://github.com/Farama-Foundation/HighwayEnv
venue: "Farama Foundation 官方项目文档与代码"
tags: [autonomous-driving, simulation, dqn, reinforcement-learning]
status: complete
updated: 2026-12-04
summary: "HighwayEnv 是 Gymnasium 战术驾驶模拟器，能用结构化观测或图像训练策略；默认高速公路元动作改变目标车道或速度，不是直接输出方向盘。"
related:
  - ../entities/awesome-sim2real.md
  - ../overview/lc-awesome-sim2real-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/value-based-reinforcement-learning.md
  - ../methods/safe-rl.md
sources:
  - ../../sources/sites/farama-highwayenv-docs.md
  - ../../sources/repos/farama-highwayenv.md
  - ../../sources/papers/lc_awesome_sim2real_noarxiv_131_highway-env-an-environment-for-autonomou.md
original:
  - ../../sources/sites/farama-highwayenv-docs.md
---

# HighwayEnv｜自动驾驶战术决策仿真环境

## 一句话定义

HighwayEnv 是 Farama 维护的一组 Gymnasium 驾驶场景，用可配置的观测、动作和奖励训练或比较战术决策策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DQN | Deep Q-Network | 对离散动作分别估计价值的训练方法 |
| MDP | Markov Decision Process | 定义观测、动作、转移与奖励的建模框架 |
| SB3 | Stable-Baselines3 | 快速入门调用的训练库，DQN 入口为基础版 |
| IDM | Intelligent Driver Model | 高速公路背景车的驾驶行为模型之一 |

## 为什么重要

在真实车上，决定是否换道和把车跟踪到目标车道是两个不同问题。HighwayEnv 的默认战术动作保留了这个分界；因此适合先检查状态、奖励和策略行为，不能替代轮胎、传感器或闭环安全验证。原 AwesomeSim2Real 的项目入口在此页升级，不另建同名节点。

## 核心原理

| 动作类型 | 学习策略实际输出 |
| --- | --- |
| `DiscreteMetaAction` | 左换道、保持、右换道、加速、减速分别映射为编号 0–4。控制器把目标车道或速度设定值转成车辆动作。 |
| `ContinuousAction` | 直接给连续加速度和转向控制量，可只启用纵向或横向。 |
| `DiscreteAction` | 在低层控制量上做均匀量化；不是把换道指令编号。 |

默认运动学观测由环境状态生成，不是实车感知。道路边界或速度上限会限制元动作；`get_available_actions()` 可查询当前可用项。动作空间是固定的，SB3 基础示例不会自动做动态动作掩码，边界限制也不是碰撞安全保证。

```mermaid
flowchart LR
  scene["道路、ego 与背景车状态"] --> obs["选择运动学或图像观测"]
  obs --> qnet["离散策略输出动作编号"]
  qnet --> meta["元动作调整目标车道或速度"]
  meta --> servo["低层跟踪器"]
  servo --> sim["道路和车辆推进多个物理步"]
  sim --> stats["新观测、奖励、终止、截断"]
  stats --> qnet
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as scripts/sb3_highway_dqn.py
  participant D as SB3 DQN
  participant E as AbstractEnv
  participant C as DiscreteMetaAction / MDPVehicle
  participant R as Road
  S->>E: 创建 highway-fast-v0，reset
  S->>D: learn(20000)，save 后 load
  S->>D: predict(obs)
  D-->>S: 返回离散动作
  S->>E: step(action)
  E->>C: 这次决策的首个仿真步转发动作
  loop 本次决策的仿真步
    E->>R: road.act 与 road.step(dt)
  end
  E-->>S: 新观测、奖励、terminated、truncated、info
```

## 评测与对比

- 官方运动学示例用 SB3 `DQN(MlpPolicy)` 训练 `highway-fast-v0`，总预算 20,000 步；文档另给图像版示例，不能把训练曲线当作换环境、换传感器或真车的结果。
- 核对的版本默认 `highway-v0` 为 15 Hz 物理步、1 Hz 决策步，快速版物理频率降到 5 Hz，且减少车辆、车道及时限，关闭非受控车辆主动发起的碰撞检查。两种速度配置不适合直接混报。
- 在固定源码上，以无背景车、2 秒时限运行两步 IDLE，验证了步数、5×5 观测、时限截断和离屏渲染；未训练 DQN，未测策略成功率。

## 结论

HighwayEnv 适合验证离散战术决策接口，不代表完整的真实车辆控制或安全系统。

- 先确认动作是元动作还是低层控制，再决定 DQN、其他算法与评测口径。
- 固定版本、场景与随机种子，记录交通密度、碰撞、截断、换道次数和前向速度，不只汇报奖励。
- 不把此环境当成其他论文的实验平台；PreScan 高速公路研究与 GTA V 研究须回到各自论文。

## 工程实践

先用无模型的固定动作跑通 `reset → step → render`，记录 Gymnasium 的终止与截断，再打开随机车流训练策略。用统一的观测配置、动作映射及种子对比规则、随机和学习策略；带动作掩码时分别核对采样和评估路径。

## 局限与风险

奖励包含碰撞、速度、道路位置等偏好，奖励高不能直接解释成低事故率。快速模式的动态和普通模式不完全相同。部署另需验证感知误差、控制时延、路权、交通参与者模型及独立安全约束，本页未做这些验证。

## 关联页面

- [基于值函数的强化学习](../methods/value-based-reinforcement-learning.md)：从离散动作价值解释 DQN。
- [安全强化学习](../methods/safe-rl.md)：区分软奖励、约束和独立保护层。
- [GTA V 上的 DDQN 与 Faster R-CNN](./paper-ddqn-faster-rcnn-driving.md)：不同仿真环境下的视觉决策，不是 HighwayEnv 的结果。
- [车辆仿真和测试床](../../roadmap/depth-car-racing.md)：按战术行为、动力学与实车测试目标选工具。
- [AwesomeSim2Real 技术地图](../overview/lc-awesome-sim2real-technology-map.md)：保留原策展入口。

## 参考来源

- [Farama 三份官方文档归档](../../sources/sites/farama-highwayenv-docs.md)
- [固定版源码和离屏验证](../../sources/repos/farama-highwayenv.md)
- [原 AwesomeSim2Real 清单出处](../../sources/papers/lc_awesome_sim2real_noarxiv_131_highway-env-an-environment-for-autonomou.md)

## 推荐继续阅读

- [官方 Getting Started](https://highway-env.farama.org/quickstart/)
- [官方 Agent Examples](https://highway-env.farama.org/content/algorithms/)
- [官方 Actions API](https://highway-env.farama.org/actions/)
