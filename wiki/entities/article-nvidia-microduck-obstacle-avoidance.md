---
type: entity
project_id: article-nvidia-microduck-obstacle-avoidance
project: https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance
tags: [blog, microduck, robot-navigation, reinforcement-learning, sim2real, tof, isaac-lab]
status: complete
updated: 2026-12-28
summary: "固定 Microduck 行走策略，只训练接受 ToF 历史与速度请求、输出三维速度残差的上层避障控制器。"
original: ../../sources/blogs/nvidia-microduck-obstacle-avoidance.md
sources:
  - ../../sources/blogs/nvidia-microduck-obstacle-avoidance.md
  - ../../sources/repos/isaaclab-microduck-tof-nav.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/sim2real-transfer-workflow.md
  - ./pollen-microduck.md
  - ./pollen-microduck-rl.md
---

# NVIDIA Microduck：固定行走策略的 ToF 避障 Sim2Real 教程

[原文](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance) · [固定代码](https://github.com/isaac-sim/IsaacLab/tree/802b8d5daa12b42c48ee205de506a07b08d412c1) · [部署 README](https://github.com/isaac-sim/IsaacLab/blob/802b8d5daa12b42c48ee205de506a07b08d412c1/scripts/deploy/microduck_tof_nav/README.md)

## 一句话定义

单独训练新的避障 actor 来修正手柄给定的速度，行走 actor 的参数不变；Newton 中模拟与随机化头部 ToF 测距，Isaac Lab 完成强化学习，ONNX 避障网络由笔记本推理并把速度交给机器人原有行走控制。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ToF | Time of Flight | 飞行时间测距 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| ONNX | Open Neural Network Exchange | 神经网络交换格式 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |
| USD | Universal Scene Description | 仿真场景和资产描述格式 |

## 为什么重要

能稳定行走的策略不必因新增感知任务而重新学习步态；把避障设为速度残差，可以复用已有执行能力并独立检查感知、速度命令和行走输出契约。此方案属于手柄辅助局部避障，不等于全局自主导航。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | NVIDIA 社区文章作者 Oluwaseun Doherty、Oyindamola Omotuyi、Richard（页面账户 AntRi31） |
| 发布时间 | 2026-11-24（官方 HF 文章页；非 12 月新论文） |
| 仿真 | Isaac Lab 的 exp/microduck 分支，Newton 与 SimReady 资产 |
| 控制层级 | 上层 PPO 50 Hz 输出三维残差，下层冻结 walking actor 消费限幅速度请求 |
| ToF | VL53L5CX，8×8 网格、15 Hz，45° FOV，0.12–4 m 量程 |
| 硬件 | Microduck 上原行走策略；笔记本运行新 ONNX 导航策略，使用 SSH 启动遥测及手柄代理 |

## 核心原理

1. 训练前导出官方 backlash 行走策略；MicroDuckWalkingAction 将其参数设为无需梯度，apply_actions 使用 no_grad。PPO actor、critic、归一化器和优化器独立初始化。
2. 采样不同障碍物布局、位置和旋转，混合走廊、障碍簇、通路、障碍墙。SimReady 资产与锥桶原语组合；真实传感器日志用于测距建模，模拟采集周期、安装偏差、噪声、丢帧/缺失测量以及传输延迟。策略读取缓存，不在每一控制步重新采集射线。
3. Actor 接收可部署的本体状态、请求速度、历史动作和 ToF；critic 另用仿真特权障碍物信息。奖励包括目标进展、跟踪命令与到达、绕障，惩罚危险接近、急变命令与终止失败。
4. 3 维输出是归一化速度残差，不是关节角：先加到请求速度，再限制速度、变化率与侧向可行范围，之后由固定行走策略执行。收到零请求或陈旧/缺失 ToF 时停止导航速度输出。

## 流程总览

```mermaid
flowchart TD
  A["游戏手柄请求 vx vy wz"] --> B["避障 actor 50 Hz"]
  T["头部 8×8 ToF 15 Hz"] --> H["十控制步历史和年龄"]
  H --> B
  P["本体状态及上一动作"] --> B
  B --> C["三维残差加速度请求并限幅"]
  A --> C
  C --> W["冻结 walking actor"]
  W --> J["关节控制"]
  J --> P
  S["仿真特权状态"] --> K["仅训练 critic"]
  K --> B
```

## 工程实践

固定分支 [802b8d5d](https://github.com/isaac-sim/IsaacLab/tree/802b8d5daa12b42c48ee205de506a07b08d412c1)，部署代码的输入契约是 1343 维，输出 3 维。零基闭区间如下；这描述避障网络，不是冻结步态的输入。

| 索引 | 输入 |
|---|---|
| 0–2 | 陀螺仪 |
| 3–5 | 投影重力 |
| 6–19 | 14 关节位置相对默认姿态 |
| 20–33 | 14 关节速度（晚一控制步） |
| 34–36 | 上一动作 |
| 37–39 | 请求速度 |
| 40–49 | 头/身体位姿命令固定为零 |
| 50–52 | 上一实际应用速度 |
| 53–1332 | 十个控制步样本，每步 64 个距离（m）和 64 个有效标志，旧到新 |
| 1333–1342 | 各样本的年龄（s） |

十步历史覆盖约 200 ms，只有约三个不同的 15 Hz 原始帧；并非 50 Hz 独立深度图。robotd 报告 15 个关节，部署删去索引 9 的嘴部关节，需保持训练与部署顺序。归一化在 ONNX 中。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant R as 机器人 relay_on_duck
  participant N as 笔记本 Navigator
  participant O as CPU ONNX
  participant P as padproxy_on_duck
  participant W as robotd 固定行走策略
  R->>N: body state 50 Hz 与异步 ToF 帧
  P->>N: 手柄请求
  N->>N: Navigator.step 拼接历史和年龄
  N->>O: obs 1343
  O-->>N: 三维残差
  N->>N: command_from_action 和 tick 检查
  N->>P: 最终速度命令
  P->>W: robot.move 或停止
  W-->>R: 本体反馈
```

dry-run 只读取遥测和打印拟议命令，不发送运动命令。实际导航默认 0.15 m/s 前速上限、中央有效区近距离刹车与陈旧输入停止；手动驾驶可绕过导航和附加刹车，不能把这些软件保护当作经认证的硬件安全保证。教程的真机操作要监督，先在无障碍环境确认停止。

## 实验与证据

- 教程给出 16,384 并行环境、1,500 PPO 迭代配置；另明确报告 **DGX Spark 4,096 环境、3,000 PPO 更新约 6 小时**，不是最低配置，也不是其他显卡耗时保证。
- 播放评估换 seed 6173，导出 TorchScript 和 ONNX（外部权重数据文件须随模型）；录像 1,000 步约 20 秒。作者真实障碍物演示含真机录像、日志三维重建及人工干预标记，未提供多次试验成功率，不能据此宣称无人干预或鲁棒性统计。
- 独立检查实际固定源码，19 个 Python 文件 AST 解析通过，提取原始部署函数并以 NumPy 运行 6 个合成断言（速度/侧向约束、陈旧/缺失/零请求停止、关节映射、中心测距）。未运行全量依赖测试、GPU 训练、ONNX 权重或真机。

## 局限与风险

前向测距难覆盖侧后方，缺失数据、地板反射和网络延迟会影响表现。训练时限幅与部署额外刹车不能替代系统安全验收。公开源码包含训练和部署入口，但本次未下载模型权重或资产，也未测定实际机器人闭环延迟。

## 结论

最有价值的是分层接口：冻结步态，新增基于感知的局部速度修正。工程复现应固定 walking checkpoint、检查输入索引和传感器年龄，再分别验收避障与行走。

## 关联页面

- [机器人导航流程](../methods/robot-navigation-workflow.md)
- [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)
- [Pollen Microduck](pollen-microduck.md)
- [Microduck RL](pollen-microduck-rl.md)

## 参考来源

- [官方教程归档](../../sources/blogs/nvidia-microduck-obstacle-avoidance.md)
- [固定源码归档](../../sources/repos/isaaclab-microduck-tof-nav.md)

## 推荐继续阅读

- [官方教程](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance)
- [Microduck 训练与部署](pollen-microduck-rl.md)
