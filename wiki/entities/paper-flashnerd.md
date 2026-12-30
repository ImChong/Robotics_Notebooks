---
type: entity
project_id: flashnerd
arxiv: "2610.09130"
code: "https://github.com/newton-physics/newton-neural"
repository_owner: newton-physics
docs: "https://newton-physics.github.io/newton-neural/latest/index.html"
tags: [paper, simulator, robot-dynamics, contact, reinforcement-learning, sim2real, nvidia]
status: complete
updated: 2026-12-30
summary: "FlashNeRD 以有界历史的流式神经动力学替代机器人解析动力学，并保留 Newton 碰撞或 MJWarp 双向约束求解，以加速策略训练。"
original:
  - ../../sources/papers/flashnerd-arxiv-2610-09130.md
sources:
  - ../../sources/papers/flashnerd-arxiv-2610-09130.md
  - ../../sources/repos/newton-neural-flashnerd.md
  - ../../sources/sites/isaac-lab-v310-release-renderers-nerd.md
related:
  - ./isaac-lab.md
  - ./newton-physics.md
  - ./mujoco-warp.md
  - ../methods/model-based-rl.md
  - ../methods/reinforcement-learning.md
---

# FlashNeRD：面向接触丰富机器人的流式神经动力学

[论文](https://arxiv.org/abs/2610.09130v1) · [开源代码](https://github.com/newton-physics/newton-neural) · [Newton Neural 文档](https://newton-physics.github.io/newton-neural/latest/index.html) · [Isaac Lab 3.1 集成](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/how-to/neural_robot_dynamics.html) · [NVIDIA 发布原帖](https://x.com/NVIDIARobotics/status/2135767393507098641)

## 一句话定义

用从参考求解器录制的数据训练机器人状态转移网络，再将网络装进 Newton 物理求解接口，替换耗时动力学步而不重写强化学习任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| NeRD | Neural Robot Dynamics | 机器人专用的学习动力学 |
| PPO | Proximal Policy Optimization | 策略训练算法 |
| MQA | Multi-Query Attention | 多查询共享键值头 |
| KV | Key-Value | 流式注意力历史缓存 |
| MJWarp | MuJoCo Warp | GPU 并行解析动力学与接触求解 |
| NRMSE | Normalized Root Mean Square Error | 归一化均方根误差 |

## 为什么重要

强化学习不一定缺策略 GPU 算力：每个环境的多个物理子步与迭代约束求解也会耗尽吞吐。FlashNeRD 复用已录制的本体状态、控制与接触转移模型，适合同一本体的不同下游策略；它不是直接输出关节命令的通用运控策略。NVIDIA 于 2026 年 10 月 6 日发表论文，12 月 Isaac Lab 3.1 已接入相关可选后端。

## 核心原理

1. **输入与监督：** 关节 q、qd、浮动基座姿态及线/角速度、执行器控制、重力方向和外部接触特征；机器人局部坐标系表达。预测一步状态增量（姿态使用旋转复合），或混合模式的预约束关节自由加速度。随机状态与控制采集，不依赖专家奖励。
2. **流式时序：** 并行 attention / SwiGLU FFN、合并线性投影、一个共享 KV head；每帧只推断最新输入。各层滑动 span 保留训练支持的时间范围，R=1+Σ(S−1)，默认四层 span 4 时为 13 帧；论文表 I 使用十帧。每环境独立 reset 清理缓存。
3. **显式接触：** 解析检测保留，固定探针适合平地足底，可变接触集通过行嵌入、掩码池化和接触数量恢复碰撞边缘/不同表面的信息。网络不自己猜测几何碰撞，容量不足仍会丢信息。
4. **双向交互：** 神经网络只预测自由运动；MJWarp 对机器人及物体共享求解约束、积分并反馈状态。若物体反作用不反馈给机器人，抓取训练可能严重偏离真实动力学。

## 流程总览

```mermaid
flowchart TD
    A["参考物理求解器"] --> B["随机初态和控制采集"]
    B --> C["记录状态、接触及监督标签"]
    C --> D["训练 FlashNeRD"]
    D --> E["保留世界的闭环误差审计"]
    E --> F{"部署的仿真任务"}
    F --> G["独立神经动力学"]
    F --> H["自由运动预测 + MJWarp 约束"]
    G --> I["Isaac Lab PPO"]
    H --> I
    I --> J["独立解析后端验证"]
    J --> K["另行真机验证"]
```

## 运行时接口

| 路径 | 状态推进 | 适用边界 |
|---|---|---|
| newton_nerd / SolverNeRD | state/control/contact → 一控制周期状态增量 → FK | 固定/浮动基座，静态接触场景；不推进其他动态物体 |
| newton_mjwarp_nerd / SolverNeRDMuJoCo | state/control → joint_qdd_free → MJWarp 共同约束与积分 | 当前固定基座，无 contact_input，保持物理子步，适合推、抓物体 |

```mermaid
sequenceDiagram
    participant L as Isaac Lab
    participant N as SolverNeRD 或 SolverNeRDMuJoCo
    participant M as FlashNeRD / NeRDStepper
    participant W as MJWarp
    L->>N: 状态和控制
    alt Standalone
        N->>M: 状态、控制及碰撞特征
        M-->>N: 下一帧状态增量
        N->>N: 写回并更新 FK
    else Hybrid
        N->>M: 状态和控制
        M-->>W: 自由加速度
        W-->>N: 约束后机器人和物体状态
    end
    N-->>L: 下一状态
    L->>L: 观测、回报及终止
```

固定源码中检查 frame_dt、不变的执行器契约与 reset 历史清除。独立模式一个神经步覆盖录制的完整控制周期：例如 20 ms 轨迹帧由原 4 个 5 ms 子步采出，则神经 solver 使用 sim.dt=20 ms、decimation=1，而非 sim.dt=5 ms。混合模式不这样改；模型要与实际求解的物理步长一致。

## 评测与对比：证据口径

| 证据 | 条件 | 结果 |
|---|---|---|
| 12 月 23 日 NVIDIA 发布贴 | PPO，65536 并行环境，相对 MJWarp | ANYmal C 3.38×；Franka Reach 1.77× 吞吐 |
| 论文表 I | GB200，512000 batch，仅模型 | CartPole 67.7 vs 1.22 M/s；Franka 25.0 vs 0.981 M/s；G1 24.8 vs 0.976 M/s |
| 论文图 5 | GB200，16384 环境、300 PPO 迭代，单 seed/方法 | 首过奖励阈值 34.3 vs 129.9 s，整段 79.1 vs 255.9 s（Flash vs MJWarp） |
| 论文表 II | 六平台 DIAL-MPC，执行在 MJWarp | 6/6 vs 固定探针 NeRD 1/6；1720 vs 2441 ms/决策，非实时 |
| 论文 §IV-D | Allegro 512 episode，解析评估 | 双向/解析/单向每回合达成目标 14.26/14.49/1.79 |

发布贴由同一官方账号转存核验；未获取原图测试配置。论文 PPO 时间排除动力学采数/拟合/初始化。所有数据为作者报告；百万 transitions/s、仿真步提速、完整 PPO 吞吐和达到奖励阈值耗时不可混用。没有本篇真机验证。

## 结论与工程实践

- 优先用于同一本体、大批量环境、物理步成为瓶颈的任务。新本体、不同驱动器与时间步，必须重新核对数据覆盖和动力学模型。
- 恒定 checkpoint 时先检查留出轨迹误差，再换回解析 solver 验证同策略，分别统计摔倒率、跟踪误差、任务回报与训练墙钟时间。
- 双向操作要保留物体反作用；当前混合模式不以相对 MJWarp 的物理步加速为主要目标。
- 项目公开 Apache-2.0 代码、CC BY 4.0 文档，预览接口。可用独立与混合示例学习 workflow，但真机数据微调工具和端到端可微 rollout 仍列为计划。未验证 RTX 3070 8GB。
- 当前静态源码核查 111 个 Python 文件 AST、原始时间步函数 6/6 断言；未实际运行 Newton/PyTorch/GPU，非复现论文结果。

## 局限

接触容量、分布外动作、时序历史不足、质量/惯量/驱动参数变化均会削弱准确性；不能将神经网络当作任意物体的通用物理引擎。机器人特定 checkpoint 不会随着运行时随机化自动符合新的动力学。官方演示没有报告真实成功率及预训练总成本。

## 关联页面

- [Isaac Lab](./isaac-lab.md)：训练任务框架与两种 NeRD 适配配置。
- [Newton](./newton-physics.md)：场景与 solver 接口。
- [MuJoCo Warp](./mujoco-warp.md)：解析动力学、参考数据和混合求解。
- [Model-based RL](../methods/model-based-rl.md)：利用模型收集经验与独立评估的边界。
- [强化学习](../methods/reinforcement-learning.md)：PPO 策略优化、样本吞吐和完整训练成本的区别。

## 参考来源

- [论文核读档案](../../sources/papers/flashnerd-arxiv-2610-09130.md)
- [实现及官方演示核查](../../sources/repos/newton-neural-flashnerd.md)
- [Isaac Lab 3.1 版本化核查](../../sources/sites/isaac-lab-v310-release-renderers-nerd.md)

## 推荐继续阅读

- [原始 NeRD，CoRL 2025](https://proceedings.mlr.press/v305/xu25g.html)：机器人中心坐标和接触建模。
- [模型架构](https://newton-physics.github.io/newton-neural/latest/guide/models.html) 与 [性能指南](https://newton-physics.github.io/newton-neural/latest/guide/performance.html)：默认配置及测量边界。
