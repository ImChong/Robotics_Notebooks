---
type: entity
project_id: cbwbt-heuristic-whole-body-tracking
title: "Heuristic learning for humanoid whole-body tracking"
project: https://fxxie2.github.io/cbwbt_blog/
code: https://github.com/fxxie2/cbwbt_blog
repository_owner: fxxie2
tags: [humanoid, motion-tracking, heuristic-learning, model-predictive-control, coding-agent, mujoco, cross-embodiment]
status: complete
updated: 2026-12-31
summary: "编码智能体离线迭代规则和模型控制程序，在线用 EKF 与单次 iLQR 滚动优化追踪全身运动。通用版 14 种人形仿真 833/840 完成，未验证真机，跨本体修正发生在初次测试后。"
original:
  - ../../sources/sites/cbwbt-project.md
sources:
  - ../../sources/sites/cbwbt-project.md
  - ../../sources/repos/cbwbt-blog.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/model-predictive-control.md
  - ../methods/lqr-ilqr.md
  - ../methods/coding-agent-verification-loops.md
  - ./beating-neural-nets-with-code.md
  - ./paper-supermimic.md
---

# CBWBT｜Heuristic learning for humanoid whole-body tracking

[官方技术博客](https://fxxie2.github.io/cbwbt_blog/) ｜ [跨本体篇](https://fxxie2.github.io/cbwbt_blog/cross.html) ｜ [MIT 源码](https://github.com/fxxie2/cbwbt_blog) ｜ [固定版本](https://github.com/fxxie2/cbwbt_blog/tree/94e310af0566c157805ee3ba2387d6d2121e8142)

Fengze Xie、Yuyang Wang、Yisong Yue。作者技术博客与可运行程序（本次核查未见该项目独立论文；原文引用的 SuperMimic 是另一项工作）。

## 一句话定义

让编码智能体在开发期反复改写全身跟踪程序及参数，冻结后不再调用大模型，而由基于机器人动力学的状态估计、启发式参考调整和 iLQR 实时计算下一组关节位置目标。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| HL | Heuristic Learning | 开发期由编码智能体迭代可执行规则 |
| WBT | Whole-Body Tracking | 全身动作跟踪 |
| EKF | Extended Kalman Filter | 扩展卡尔曼滤波，估计浮动基状态与校准 |
| iLQR | Iterative Linear Quadratic Regulator | 沿旧轨迹线性化并反向求解局部控制修正 |
| MPC | Model Predictive Control | 滚动时域预测，仅执行首个控制目标 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |
| CoM | Center of Mass | 质心 |

## 为什么重要

普通学习式 tracker 从参考轨迹和本体观测直接输出动作，主要在线计算是网络推理。CBWBT 在线计算的是明确动力学与代价的滚动优化，开发阶段仍需要大模型试错和仿真调参。不同的训练/开发成本、控制器运行成本与真机证据应分列；源代码短并不自动代表更安全，尤其当动力学模型存在偏差。

## 流程总览

```mermaid
flowchart LR
    A["开发：机器人模型、练习动作、不可改裁判"] --> B["编码智能体迭代规则与权重"]
    B --> C["仿真评测"]
    C --> B
    C --> D["冻结 C 与 Python 程序"]
    E["编码器、IMU、已发命令"] --> F["EKF 与延迟估计"]
    G["下一秒参考"] --> H["支撑、落足、制动与参考适配"]
    F --> H
    H --> I["混合接触动力学 rollout"]
    D --> I
    I --> J["iLQR 单次反向扫"]
    J --> K["首个关节位置目标"]
    K --> L["位置驱动与仿真/机器人"]
    L --> E
    J -->|"保存剩余计划"| I
```

## 核心原理

- EKF 每 5 ms 用受控动力学预测、用编码器和一套 IMU 残差校正，估计根位置/速度、姿态、摩擦、躯干质心偏差及六组腿部编码器偏差；比较不同龄期命令导致的关节速度以估计到达延迟（候选约至 50 ms）。没有绝对位置测量，所以水平漂移并未消失。重放未到命令再开始规划，减少估计时刻和生效时刻不一致。
- 常规预测时域 16 步×20 ms=320 ms（低姿态可 19 步、侧手翻 20 步；X2 前翻分支另有 10 步）。初段 MuJoCo 接触，后段更粗的可微接触近似；平滑法向力和摩擦、质心和角动量修正捕获点，并用参考未来支撑加权、落足和制动来改善可行性。前一计划 warm start，经一次反向递推更新；固定步长约 0.68–0.86，不做随机 rollout 采样，也不等同全局求优。
- X2 专用后翻采用根据机器人模型离线搜索出的 launch 表等两张约 1.1 KB 小表；无记录动作库内嵌，但并不意味着所有动作由通用优化自然涌现。T2 专用版重写了规则；跨本体版省略 X2 后翻起跳/撑手表。
- 跨本体版：统一浮动基铰链 MJCF 与真实电机表，识别腿/腰/臂与关节轴符号、脚底接触及站姿；按腿长、总质量、质心高度等对长度阈值/增益归一化。每种本体按 DOF 编译同一 C 内核，非每种机器人训练网络。原始参考用 GMR 重定向，再修正脚底水平、支撑位置、蹲姿关节可行域及手部间隙；必要时降低动作播放速度。模型与参考误差是控制效果的重要变量。

## 工程实践：输入输出与时钟

| 项目 | 具体契约 |
|---|---|
| 仿真 / 观测 | dt=0.005 s、200 Hz，4 子步为一决策；流式观测包含 gyro(3)、accel(3)、quat(4，WXYZ)、joint_pos(N)、joint_vel(N)，一行每 5 ms（正常决策四行，第一行特殊处理） |
| G1 通用模型 | N=29，单行 68 个数；正常四行共 272 数，另有 step、累积已发目标历史 issued，不是固定 272 维神经网络输入 |
| 参考 | 50 Hz，最多当前+50 未来帧。G1 qpos [T,36]、qvel [T,35]；14 body 的 pos、quat、lin 为 [T,14,3/4/3]，完整 Reference 还含 ang [T,14,3]，通用控制器核对/使用前五个字段；不是关节角单独输入 |
| 输出 | G1 29 维绝对关节位置目标，50 Hz，位置驱动负责低层力矩。X2/T2 有 31 关节（29 主动跟踪，头部两关节保持零），X2 host 组装 31 个位置目标及 PD 增益。 |
| 超时 | C 以约 15.5 ms CPU time 截止并回退；仿真按 5 ms 向上量化计算时间，再叠加通信延迟和丢包。作者单核 p50/p99/max 是处理时间，不是端到端新鲜度或真实电机闭环延迟。 |
| X2 ROS2 | host.tick 每 5 ms，track 每四次新目标；输入 31 个关节及骨盆 IMU，默认只听不发布，传感器静默或异常进入 damping。仅模拟消息验收；T2 和通用 G1 尚无真机部署证据。 |

## 源码运行时序图

```mermaid
sequenceDiagram
    participant E as cbwbt.evaluate
    participant S as sensors.Stream
    participant C as Controller.act
    participant F as estimator.c f
    participant P as Planner.act plan.c run
    participant M as MuJoCo plant
    E->>C: reset with model and reference window
    loop Nominal 20ms policy cycle
      E->>S: packet with step and issued history
      S-->>C: IMU and encoder rows via evaluator
      E->>C: act with packet and reference
      C->>F: validated rows and historical targets
      F-->>C: estimated state and lag
      C->>P: state calibration and reference
      P-->>C: joint targets or guarded fallback
      C-->>E: absolute joint targets
      E->>E: enqueue arrival after simulated latency
      loop Four 5ms physics steps
        E->>M: arrived command and torque-speed limit
        M-->>S: simulated sensor samples
      end
      E->>E: score errors and completion
    end
```

实际入口在 [code_cross](https://github.com/fxxie2/cbwbt_blog/tree/94e310af0566c157805ee3ba2387d6d2121e8142/code_cross) 的 evaluate.py / controller.py；evaluate 在可执行时刻打包，若处理超时可跳过控制 tick，不把上图视作硬实时保证。X2 专用入口与 Host 另见[代码归档](../../sources/repos/cbwbt-blog.md)。

## 评测与结果

作者报告（全部为仿真，三随机种子/动作；括号为额外模拟硬件误差）：

| 组别 | X2 程序 | X2 SuperMimic | T2 专用程序 |
|---|---:|---:|---:|
| LAFAN1 | 111/141（100/141） | 138/141（133/141） | 131/141（114/141） |
| 日常 | 264/276（264/276） | 270/276（270/276） | 219/246（210/246） |
| 地面 | 138/144（136/144） | 140/144（140/144） | 134/144（130/144） |
| 后翻 | 14/21（6/21） | — | 0/21（0/21） |
| 侧手翻 | 5/12（4/12） | — | 22/24（21/24） |

- LAFAN1 正常条件关节 RMS 类跟踪误差 5.3° vs 9.5°；共同成功 110 次的位置距离 26 cm vs 68 cm；同时规则程序完成率显著更低。SuperMimic 不是统一训练预算或相同传感器接口的对照：本仓 X2 独立训练权重，使用双 IMU 20 ms 观测及 0.9 s 预览；日常/地面训练集重叠与 LAFAN1 留出条件有别。
- X2 开发 48 段消融（无计算延迟）0→19→27→36→42/48，对照 iLQR+MuJoCo 10/48、质心 MPC+QP 1/48。此结果解释可行性规则价值，不是独立测试集优势。
- 通用版覆盖 14 身体、12 动作每种五次，共 833/840（99.17%），四留出身体 237/240（98.75%），G1 59/60；仅交换模型、不缩放常数 834/840（留出亦 237/240）。但首次新身体快速起跑仅 21/40，开发者查看新身体失败后修共同估计器、电机/脚底模型、参考转换，且未重复该高速试验。最终数字不是严格一次性盲测零样本；通用版未测试跨本体杂技或地面动作。
- 单核数据 76,974 次，X2 p50 3.088 ms/p99 3.701 ms/max 4.792 ms；所有模拟运行中的峰值 9.4 ms、模拟慢机 17.5 ms。ROS2 消息仿真 500 次最大 6.6 ms。均非 G1 真机测试或端到端闭环时延。

本次独立核验：固定源码 HEAD 和原 JSON；复算 14×12×5 格子、留出身体和 G1 分组，结果一致；X2 23 项公开测试、T2 专用版 22 项通过；通用版 7 项通过（六个随仓机器人例程各三 seed，18/18；另一个 C 内核名称检查）。不是复跑完整受限动捕数据，未运行真机。详细口径见[源码归档](../../sources/repos/cbwbt-blog.md)。

## 结论

这是一条与大规模 RL motion tracker 互补的开发范式：编码智能体离线设计+调参，经典模型控制在线执行；不是消除训练/开发成本，也不是证明可替代 RL。

- 先核对不同关节、脚底接触、惯量、电机力矩-速度曲线及参考适配，再比较控制器本体。
- 以同一冻结评测协议分别记录完成率、全回合误差、共同成功误差与失败时间。
- 分离 200 Hz 状态采样、50 Hz 规划更新与底层电机伺服，不用 3 ms CPU 时间直接推断整机通信周期。
- 要验证跨本体泛化，须预先冻结代码、模型转换、参考修正及阈值，另留独立未见本体和动作。

## 局限与风险

- 仿真被控对象与规划模型接近；模拟硬件条件仅基于假设，不覆盖温升、电池压降、齿隙、结构柔性等。真机状态估计漂移、触地冲击和命令延迟仍需独立测量。
- 最多十秒与高度/倾斜完成判据不等同精准全程跟踪，重定向降速可能仅覆盖原始动作片段。X2 不擅长侧翻、受扰手倒立失败；T2 翻转未普遍解决。
- 仓库代码 MIT、模型资产许可各异；SuperMimic 比较权重仅研究使用，原 LAFAN1/BONES-SEED 测试动作需自行合规获取。
- README 声称可部署不等于实机可用。任何实机执行须先经过独立仿真和硬件验证；本次仅在 CPU 仿真/软件裁判中检查。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [MPC](../methods/model-predictive-control.md) · [LQR / iLQR](../methods/lqr-ilqr.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [Beating Neural Nets with Code](./beating-neural-nets-with-code.md)
- [SuperMimic](./paper-supermimic.md)
- [传统控制纵深 Stage 3](../../roadmap/depth-classical-control.md) · [智能体机器人纵深 Stage 2](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [作者两篇原文核读](../../sources/sites/cbwbt-project.md)
- [固定源码及复算范围](../../sources/repos/cbwbt-blog.md)
- [官方跨本体技术说明](https://fxxie2.github.io/cbwbt_blog/cross.html)
- [Jiayi Weng 的 Heuristic Learning 前置思想](https://trinkle23897.github.io/learning-beyond-gradients/)

## 推荐继续阅读

同本体动作、种子及模型条件下比较 MPC tracker 与独立训练策略；区分动作参考变化、状态估计误差和控制目标误差。
