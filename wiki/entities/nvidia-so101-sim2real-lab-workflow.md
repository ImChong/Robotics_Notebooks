---
type: entity
tags: [course, nvidia, sim2real, vla, groot, lerobot, isaac-lab, manipulation, so101, cosmos, domain-randomization]
status: complete
updated: 2026-12-08
original:
  - ../../sources/courses/nvidia_sim_to_real_so101_isaac.md
code: https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop
related:
  - ./nvidia-physical-ai-learning.md
  - ./nvidia-getting-started-isaac-lab.md
  - ./isaac-gym-isaac-lab.md
  - ./lerobot.md
  - ./paper-so-101-bench.md
  - ./lw-benchhub-tour.md
  - ./gr00t-visual-sim2real.md
  - ./sage-sim2real-actuator-gap-estimator.md
  - ../concepts/sim2real.md
  - ../concepts/domain-randomization.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../queries/sim2real-gap-reduction.md
  - ./cosmos-transfer.md
  - ./cosmos-cookbook.md
sources:
  - ../../sources/courses/nvidia_sim_to_real_so101_isaac.md
  - ../../sources/courses/nvidia_getting_started_isaac_lab.md
  - ../../sources/sites/nvidia-physical-ai-learning.md
summary: "NVIDIA 官方 SO-101 操作臂动手课：离心管瓶 pick-place 任务上，用 LeRobot 采集、GR00T N1.6 训练 VLA，并在 Isaac Lab 与真机上对比 DR、Co-training、Cosmos 与 SAGE+GapONet 四类 sim2real 策略。"
---

# Train an SO-101 Robot From Sim-to-Real With NVIDIA Isaac · SO-101 仿真到真机实训

**Train an SO-101 Robot From Sim-to-Real With NVIDIA Isaac** 是 [Physical AI Learning](./nvidia-physical-ai-learning.md) 门户下的 **中级自定进度动手课**（耗时取决于是否自行采集数据和运行训练）。学员在 **SO-101 操作臂** 上完成 **离心管瓶非结构化 pick-and-place**：先在仿真中快速迭代，再把 **视觉–语言–动作（VLA）** 策略部署到真机，并 **亲手观察** sim2real gap 及四种缓解手段的效果。

## 一句话定义

用低成本 SO-101 走完「仿真遥操作采数 → GR00T 后训练 VLA → 真机评测 → 四种 gap 策略对比」的标准 manipulation sim2real 实验课。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| AI | Artificial Intelligence | 人工智能 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| DAgger | Dataset Aggregation | 迭代收集策略诱导状态下的专家标注以纠偏的模仿学习方法 |
| RGB | Red-Green-Blue | 彩色图像通道，常与深度 (RGB-D) 配合 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **Workflow 优先于单点算法：** 课程明确 SO-101 非产线平台，价值在于可迁移到更复杂任务/机器人的 **流程**（标定、采数、训练、评测、迭代策略）。
- **四类策略对照实验：** 在同一任务上并排 **域随机化、Co-training、Cosmos 增广、SAGE+GapONet**，比只读 [Sim2Real](../concepts/sim2real.md) 概念页更易建立工程直觉。
- **与本库 GR00T 研究页分工：** [GR00T-VisualSim2Real](./gr00t-visual-sim2real.md) 聚焦 Unitree G1 上的 **PPO Teacher + DAgger RGB** 研究代码；本页聚焦 **GR00T N1.6 + LeRobot + Isaac Lab** 的 **教程级 IL/VLA 管线**。

## 任务与难点（课程设定）

- **任务：** 桌面散落离心管瓶 → 抓取 → 重新定向 → 精确放入 rack（简化 lightbox 与部分约束以降低上手难度）。
- **感知：** 主要依赖 **2D 相机**；抓取后 **腕部相机遮挡** 是刻意设计的难点，迫使策略在缺失视觉下仍能完成放置。
- **仿真动机：** 真机采数慢、有风险；仿真可并行重置，适合模仿学习批量采 demonstration。

## 流程总览

```mermaid
flowchart TD
  subgraph prep [准备]
    cal[SO-101 标定与工作台]
    code[Docker / 课程代码]
  end
  subgraph data [数据采集]
    teleopSim[仿真遥操作\nIsaac Lab + 真实 leader 臂]
    dr[Strategy 1: 域随机化\n视觉 + 物理参数]
    teleopReal[可选: 少量真机演示\nLeRobot record]
  end
  subgraph train [训练与评测]
    groot[GR00T N1.6 post-train\nVLA 策略]
    evalSim[Isaac Lab 仿真评测]
    evalReal[真机评测]
  end
  subgraph s2r [Sim2Real 策略对照]
    s1[DR 仅仿真数据]
    s2[Co-training\n公开数据 75 仿真 + 5 真机]
    s3[Cosmos 视频增广]
    s4[SAGE 量化执行器 gap\n+ GapONet 补偿]
  end
  cal --> code --> teleopSim
  dr --> teleopSim
  teleopSim --> groot
  teleopReal --> groot
  groot --> evalSim --> evalReal
  evalReal --> s1
  evalReal --> s2
  evalReal --> s3
  evalReal --> s4
```

## 源码运行时序图

### 课程主工作流：仿真采集、策略服务与双端评测

[官方 workshop 源码固定提交](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/tree/ce807d99724cb65671abec01f908a2fcb4a6eab7)（Apache-2.0）包括场景、并行环境配置、仿真遥操作/评测客户端和真机客户端，不必从 SAGE 仓推断主流程。仿真容器固定 Isaac Lab 2.3.2 和 LeRobot `e670ac5daf9b76`；真机容器的 Ada/Blackwell 两种构建均固定 GR00T `ead52833afbbf4243f8cd5e7664f48a94de03b19`。

```mermaid
sequenceDiagram
    actor U as 操作者
    participant T as lerobot_agent
    participant E as Isaac Lab 任务
    participant D as LeRobotRecorder
    participant C as 仿真或真机客户端
    participant G as GR00T 策略服务
    participant R as 仿真或真机 SO-101
    U->>T: 用物理 leader 遥操作
    T->>E: 读取 leader 关节并映射动作后推进
    E-->>T: 关节状态和相机观测
    T->>D: 录制时写入动作与观测帧
    Note over D,G: 可用课程检查点，或以演示后训练后启动服务
    C->>R: 获取双相机和本体状态
    C->>G: 提交图像、5 个臂关节、夹爪与指令
    G-->>C: 返回动作块
    C->>R: 逐步下发关节位置命令
    Note over C,R: 仿真按成功终止或超时重置；真机由操作者监督和中止
```

- **仿真采集：** `scripts/lerobot_agent.py` 读取 leader 的 `get_action()`，经 `real_to_sim_obs_processor` → `env.step`；开启录制才调用 `LeRobotRecorder.push_frame_to_buffer`。
- **仿真评测：** `scripts/lerobot_eval.py` 热身 10 步后调用 `GR00TRemotePolicy`；`utils/lerobot_interface.py` 转换仿真关节读数，并将 `external_D455` / `ego` 映射为 `front` / `wrist`。动作队列为空才向服务查询，默认每次最多执行 16 步；按 `terminated and not truncated` 计成功，回合结束重置环境与策略队列。
- **真机评测：** `docker/real/scripts/so101_eval.py` 的 `So100Adapter` 打包相同语义的前视/腕视、5 个臂关节 + 1 个夹爪与语言指令，向同一 GR00T server 查询。客户端最多执行前 16 步，单步目标间隔约 1/30 秒；不等于模型 30 Hz 推理。此脚本没有自动入架成功判定或回合超时，操作者需监控并中止。
- **源码入口：** [仿真采集](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/blob/ce807d99724cb65671abec01f908a2fcb4a6eab7/source/sim_to_real_so101/scripts/lerobot_agent.py) · [仿真评测](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/blob/ce807d99724cb65671abec01f908a2fcb4a6eab7/source/sim_to_real_so101/scripts/lerobot_eval.py) · [关节与相机适配](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/blob/ce807d99724cb65671abec01f908a2fcb4a6eab7/source/sim_to_real_so101/utils/lerobot_interface.py) · [真机评测](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/blob/ce807d99724cb65671abec01f908a2fcb4a6eab7/docker/real/scripts/so101_eval.py)。

### Strategy 4：执行器测量与回放

课程另用独立 [SAGE 仓库](https://github.com/isaac-sim2real/sage) 比较成对轨迹；其仿真回放、真机采集与分析时序如下：

```mermaid
sequenceDiagram
    autonumber
    actor U as 开发者
    participant SIM as scripts/run_simulation.py<br/>(JointMotionBenchmark)
    participant REAL as scripts/run_real.py<br/>(so101_collector_main)
    participant HW as SO-101 硬件<br/>(/dev/ttyACM0)
    participant OUT as output/{sim,real}/<br/>CSV 数据集
    participant ANA as scripts/run_analysis.py<br/>(RobotDataComparator)
    U->>SIM: --robot-name so101 --motion-source custom<br/>--motion-files ... --output-folder output
    SIM->>SIM: SimulationApp + set_motion() + run_benchmark()
    SIM-->>OUT: 写 output/sim/.../{joint_list.txt,control.csv,state_motor.csv}
    U->>REAL: --robot-name so101 --motion-files ...<br/>--robot-port /dev/ttyACM0 --robot-type so101_follower
    REAL->>HW: So101Collector.collect_motion()
    HW-->>REAL: 关节状态采样
    REAL-->>OUT: save_sage_format() 写<br/>output/real/.../{control.csv,event.csv,state_motor.csv}
    U->>ANA: --robot-name so101 --motion-source custom<br/>--motion-names "*" --output-folder output
    ANA->>OUT: 读取 sim 与 real 配对轨迹
    ANA-->>U: visualize_all_comparisons() + analyze_all_data()<br/>输出对比图与 metrics_summary.xlsx
```

- **复现抓手**：仿真入口需通过 `${ISAACSIM_PATH}/python.sh scripts/run_simulation.py` 启动（依赖 Isaac Sim 5.0.0 / Isaac Lab 2.2.0）；SO-101 真机采集需在装有 `lerobot[feetech]` 的环境中运行 `scripts/run_real.py --robot-name so101`（详见仓内 `docs/LEROBOT_REAL.md`）。
- **核查源码文件**：`README.md`、`docs/LEROBOT_REAL.md`、`scripts/run_simulation.py`、`scripts/run_real.py`、`scripts/run_analysis.py`、`sage/simulation.py`、`sage/real_so101/so101_lerobot_collector.py`、`sage/analysis.py`。

## 工程实践

先记录标定、相机名称、关节次序、检查点与评测场景，再比较同一模型在两个域的表现。可优先用官方基线检查点与非随机评测环境验证接口，再加大光照和物体初始状态扰动。

## Sim2Real 理论锚点（课程第 03 章）

官方将 gap 归纳为四类，并强调 **「高仿真成功率不会自动迁移」**：

| 类别 | 典型来源 |
|------|----------|
| Sensing | 相机噪声/畸变、深度伪影、光照差异 |
| Actuation | 摩擦、回差、热效应、控制周期差异 |
| Physics | 接触模型、可变形体、流体/颗粒 |
| Modeling | CAD 与实物偏差、质量惯量估计误差 |

迁移困难还来自 **分布偏移、感知误差累积、未建模动力学、实时约束**——与 [sim2real-gap-reduction](../queries/sim2real-gap-reduction.md) 中的根因分类一致。

## 四种 Sim2Real 策略（课程实验轴）

### Strategy 1：Domain Randomization（仿真遥操作）

- 在 Isaac Lab 中用真实遥操作臂驱动 **仿真 SO-101**，采集模仿学习演示。
- 随机化视觉（颜色/纹理/光照/相机外参）与物理（质量摩擦、关节阻尼、执行器延迟与噪声等）。
- **优点：** 不需真机增广即可扩大分布；**局限：** 调参偏经验，动作可能偏保守。

### Strategy 2：Co-training（仿真 + 少量真机）

- 教学示例是 70–100 条仿真配约 5 条真机；[官方资源表](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/datasets-and-models.html)明确区分**公开混合数据 75 仿真 + 5 真机**与**已发布共训检查点 75 仿真 + 50 真机**，不可当成同一配方。
- 缓解「仿真-only 分布偏移」与「真机-only 样本不足」的两难。

### Strategy 3：Cosmos 数据集增广

- **Cosmos** 作为 Physical AI **世界基础模型**，从演示视频 + 文本 prompt 生成光照、物体位姿、背景等多样 **逼真视频**，补足 DR 无法覆盖的「合成感」与全新场景。课程 ingest 时对应 **Cosmos 2.x / Predict 系** 工作流；要 **保住几何、只换外观** 时走 [Cosmos Transfer](./cosmos-transfer.md)（depth/edge/seg/vis，配方见 [Cookbook](./cosmos-cookbook.md)）；后续 **全模态单栈** 见 [Cosmos 3](./cosmos-3.md)（Generator T2V/I2V 与 policy rollout）。
- 可与 depth/edge/seg 等控制信号组合。官方表分别给出 **75 仿真 + 7 增广**与 **75 仿真 + 70 增广**两套资源；视频外观变化本身不证明动力学或动作标签仍匹配。

### Strategy 4：SAGE + GapONet（执行器层）

- 针对 hobby servo **回差沿运动链累积** 等 **执行器 gap**：先用 [SAGE](./sage-sim2real-actuator-gap-estimator.md) 对同一轨迹做仿真/真机成对对比与可视化，再用 **GapONet** 建模复杂执行器动力学。
- 与 Strategy 1–3 主要面向感知/视觉/数据分布形成互补。

## GR00T 与 VLA 在本课中的角色

- **Isaac GR00T：** 通用人形/机器人基础模型研究与数据管线；本课使用 **GR00T N1.6** 做 **post-training**（预训练已吸收大规模视觉–语言–机器人数据，后训练对准 SO-101 与离心管瓶任务）。
- **VLA 接口：** 多相机 RGB + 自然语言（如 “Pick up the red vial…”）与校准后的关节状态 → 分块的关节位置指令（5 臂 + 1 夹爪）。
- **课程设置：** 完整后训练需数小时 GPU；课程提供 **任务后训练 checkpoint** 以便学员聚焦 workflow 与策略对比（脚本与自训流程一致）。

详见 [VLA](../methods/vla.md) 方法页；人形视觉 sim2real 研究实现见 [GR00T-VisualSim2Real](./gr00t-visual-sim2real.md)。

## LeRobot 与 Isaac Lab

- **LeRobot：** 真机/仿真侧 **演示录制、数据集格式与 Hugging Face Hub**（课程示例 `lerobot-record`，机器人类型 `so101_follower` / `so101_leader`）。
- **Isaac Lab：** 仿真环境、并行 rollout、仿真评测与 DR 场景重置。

## 局限与常见误区

- [仿真评测章](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/11-sim-evaluation.html) 的 50–70% 是其 75 条仿真示范基线在指定配置下的预期范围，受瓶子滚动与光照影响，不是真机成功率、本次复跑值或四种策略的统一横评。
- 本次核对为官方文档与固定源码核对，未运行课程容器或真机。

- **把本课当成 SO-101 硬件评测：** 重点是 **流程与策略对照**，不是臂展/负载极限。
- **只跑预训练模型不读 Strategy 4：** 执行器 gap 在低成本舵机臂上往往显著，需 SAGE 量化后再调 DR 范围或补偿模型。
- **与 GR00T-VisualSim2Real 混为一谈：** 后者是 G1  loco-manipulation 的 **特权 Teacher + RGB Student** 研究 repo，算法栈与任务不同。

## 参考来源

- [SO-101 Sim2Real 课程归档](../../sources/courses/nvidia_sim_to_real_so101_isaac.md)
- [Physical AI Learning 门户](../../sources/sites/nvidia-physical-ai-learning.md)
- [官方课程](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html)
- [官方 Workshop 源码（固定提交）](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/tree/ce807d99724cb65671abec01f908a2fcb4a6eab7) · [数据集与检查点](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/datasets-and-models.html)

## 关联页面

- [NVIDIA Physical AI Learning](./nvidia-physical-ai-learning.md)
- [NVIDIA Getting Started With Isaac Lab](./nvidia-getting-started-isaac-lab.md) — 同门户的 RL / manager 入门课，不是 VLA 真机课
- [Sim2Real](../concepts/sim2real.md)
- [Domain Randomization](../concepts/domain-randomization.md)
- [LeRobot](./lerobot.md)
- [LW BENCHHUB TOUR](./lw-benchhub-tour.md) — 同为 Lab + LeRobot，但是仿真双臂 Piper + SmolVLA EnvHub，不是真机 GR00T
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)
- [Learning to Fold（LeHome 2026）](./paper-lehome-learning-to-fold.md) — 同硬件族竞赛方案：Isaac Sim RL + 真机 DAgger 全链路
- [SAGE](./sage-sim2real-actuator-gap-estimator.md)
- [Cosmos 3](./cosmos-3.md)
- [Cosmos Transfer](./cosmos-transfer.md) — Strategy 3 的控制翻译入口
- [Cosmos Cookbook](./cosmos-cookbook.md)
- [Manipulation](../tasks/manipulation.md)
- [SO-101 Bench](./paper-so-101-bench.md) — 同使用低成本 SO-101 操作臂，但它是空间操作研究基准，不是本课的单一离心管瓶训练与部署流程。

## 推荐继续阅读

- [Sim2Real Gap 缩减实战指南](../queries/sim2real-gap-reduction.md)
- [Comparison：Sim2Real 方法横向对比](../comparisons/sim2real-approaches.md)
- [SAGE 仓库](https://github.com/isaac-sim2real/sage)
