---
type: entity
project_id: floating-base-distillation
arxiv: "2612.19425"
status: complete
updated: 2026-12-23
tags: [paper, humanoid, whole-body-control, loco-manipulation, reinforcement-learning, oregon-state]
summary: "训练人形高层技能时去掉双腿，在仿真中用学习式浮动基控制器逼近冻结 WBC 的上身响应，GPU 每环境每策略步摊销仿真时间缩短约4.2倍；本文只验证 sim-to-sim。"
original:
  - ../../sources/papers/floating-base-distillation-arxiv-2612-19425.md
sources:
  - ../../sources/papers/floating-base-distillation-arxiv-2612-19425.md
related:
  - ../concepts/whole-body-control.md
  - ../concepts/floating-base-dynamics.md
  - ../concepts/domain-randomization.md
  - ../tasks/loco-manipulation.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-notebook-humanoid-hanoi-investigating-shared-whole-body-c.md
---

# Floating-Base Distillation：浮动基蒸馏加速人形全身控制上的技能训练

## 一句话定义

保持上层技能接口不变，在训练仿真中用无腿躯干和学习式浮动基控制器替代完整腿部动力学，再把训练好的技能切回原冻结全身控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Controller | 全身低层控制器 |
| FBC | Floating-Base Controller | 训练期浮动基控制器 |
| MHC | Masked Humanoid Controller | Digit 的冻结全身策略 |
| DR | Dynamics Randomization | 动力学随机化 |
| PPO | Proximal Policy Optimization | 技能与 Mimic FBC 的强化学习算法 |
| LSTM | Long Short-Term Memory | 循环网络 |

## 为什么重要

高层搬箱策略不控制脚，却仍要在每步 RL 仿真里计算整条腿的关节、闭链和地面接触。无腿模型可以节省采样计算，但若把躯干当完美跟踪刚体，上层会学到在真实 WBC 上不成立的搬运方式。本文用学习式仿真替身补回 WBC 的不完美响应，尤其是负载诱发的补步。

| 项目 | 内容 |
|---|---|
| 机构 | 俄勒冈州立大学（Oregon State University） |
| 作者 | Devin Crowley、Aayam Shrestha、Alan Fern |
| 发布 | 2026-12-11 arXiv v1；提交 IEEE RA-L |
| 本体/底层 | Digit V3，冻结 MHC |
| 工具 | MuJoCo，GPU 性能测试用 MuJoCo Warp |
| 开放状态 | [论文](https://arxiv.org/html/2612.19425v1) 可读；未核实本研究代码、项目页、权重和数据 |

## 核心原理

### 共享的高层输入输出

高层技能 LSTM 输入为上身本体感觉和任务状态（如箱体位姿及目标），不读取腿部状态、DR 真值和末端力真值；输出臂关节位置目标及6维根部命令：

| root index（Eq.2） | 含义 |
|---|---|
| 0 | 前向速度 |
| 1 | 侧向速度 |
| 2 | 转向角速度 |
| 3 | 躯干 roll |
| 4 | 躯干 pitch |
| 5 | 躯干高度 |

该顺序是原文数学接口，不是完整训练张量代码顺序。臂关节数量、全部观测索引、循环隐状态尺寸未在本文逐维给出。原文 §III-A 的低层控制步为50Hz，PD 为2kHz（仿真设置，未报告本研究真机时间测量）。MHC 在完整本体上输出臂残差目标与腿关节 PD 目标；训练期 FBC 输出臂残差与躯干 PD 参考6维（相对前向/侧向位置偏移及航向偏移、绝对 roll/pitch/height），通过仿真专用支撑力矩与力驱动无腿身体。两接口不能混为一组实际电机命令。

### Direct vs Mimic

- **Direct FBC**：手工将速度/转向命令映射成位移/航向参考，姿态与高度直接复制，臂残差为零。没有额外神经网络，不复现负载下的补步；原文图3中直接模型几乎立即达到1m/s目标，WBC 约0.5s逐步加速。
- **Mimic FBC**：冻结 WBC 全身仿真采样4096条轨迹，随机化物理、臂参考、根部指令以及手上的向下力。在无腿环境从随机目标时间步的上身状态初始化，重放相同命令和末端力。由 PPO 训练 LSTM，奖励是上身关节与躯干状态距离的加权指数项及稳定性正则（Eq.10）；没有可直接监督的根部力/位置参考标签。
- **完整 DR**：教师在200余个随机化参数下采样，学生低层读取 MLP 压缩的32维 DR latent。在无腿物理引擎中只应用上身参数子集，但 latent 保留腿/地面参数对 WBC 响应的影响。高层技能仍看不到 DR；部署换回原 WBC，不需要估计这份 latent。
- **末端载荷**：随机向下手力令教师演示持物引起的俯身与补步；学生看见真实仿真手力，学习复现偏离而不是消除偏离。高层在真实箱体接触的训练过程中经由这一通道体验负载。无须为每种箱体任务重新训练 FBC；仍需分别训练四个技能。

## 流程总览

```mermaid
flowchart TD
    A["完整 Digit + 冻结 MHC"] --> B["4096条上身响应轨迹"]
    C["同一根部/臂命令 + DR + 竖直手力"] --> A
    C --> D["无腿浮动基仿真"]
    B --> E["轨迹对齐奖励：复现实际偏离"]
    D --> E
    E --> F["PPO训练 Mimic FBC"]
    F --> G["冻结 Mimic FBC"]
    H["四种任务分别训练上层技能"] --> I["无腿模型 + Direct 或 Mimic FBC"]
    G --> I
    I --> J["技能控制器权重"]
    J --> K["恢复完整 Digit + 原 MHC"]
    K --> L["同一DR仿真评估：任务失败率"]
```

## 源码运行时序图

不适用：论文及可核对作者资料未发现本研究公开的可运行训练或实机代码，不能把上述机制图当作源码调用图。Humanoid Hanoi 既有公开基准和 MuJoCo Warp 并非本文蒸馏实现。

## 实验与评测

### 任务迁移质量

作者用统一的完整 Digit V3 模型、冻结 MHC 与 DR 评估五类训练配置；箱体重量2–10 kg，尺寸随机，站立任务桌位姿随机。站立拿箱和放箱时即使补步避免摔倒也判为失败；迈步任务允许正常调整脚步。原文未列清每项评测的总回合数。结果来自图4与 §VI-B：

| 技能训练环境 | 站立拿箱失败率 | 站立放箱失败率 |
|---|---:|---:|
| 完整 WBC | 7.8% | 5.6% |
| Direct FBC | 48.8% | 61.0% |
| DR-Aware Mimic FBC | 9.8% | 9.2% |
| DR-Blind Mimic FBC | 13.0% | 14.8% |
| No-DR Mimic FBC | 37.8% | 64.2% |

导航与持箱迈步在各配置的失败率至多4.0%。DR-Blind 的教师仍按随机化分布采样、技能也在 DR 下训练，仅低层不读取 DR latent；No-DR 则教师与技能都使用标称参数。因而不能将 9.8→37.8% 的差距全归给32维编码。图5显示在站立搬箱中，Mimic 和全身训练会牺牲部分手轨迹精度来保持平衡，Direct 不会。

## 采样计算成本对比（Table I）

| 平台/统计量 | 完整 WBC | Mimic FBC | Direct FBC |
|---|---:|---:|---:|
| Ryzen 9 5900X 单线程 ms/step | 9.63 | 4.91 | 3.58 |
| Ryzen 超线程 ms/step | 10.29 | 5.52 | 4.02 |
| Xeon Silver 4114 单线程 ms/step | 28.99 | 17.12 | 12.61 |
| RTX 3060 并行环境数 | 7000 | 14187 | 14290 |
| RTX 3060 摊销 μs/step/env | 73.4 | 17.8 | 16.9 |
| A40 并行环境数 | 28925 | 58560 | 59475 |
| A40 摊销 μs/step/env | 37.9 | 9.0 | 8.7 |

GPU是批次墙钟时间除环境数，不是单环境延迟。Mimic约1.7–2.0倍 CPU、4.2倍 GPU，Direct 约2.3–2.7倍 CPU、4.4倍 GPU。Mimic 额外训练一次：作者估算摊销后 CPU约0.8–1.1次、GPU约0.3次技能训练即可回本；四技能合计仿真成本约降低1.4–1.7倍 CPU、3.4倍 GPU。这不是实测完整训练墙钟、线上推理或 G1/3070 性能。

## 结论

**FBC 是训练期的仿真加速器，不是代替 WBC 的机器人运行时控制器。** 对上层不要求精确控制腿的任务，先判断是否需要模仿 WBC 的偏离，再选择简化模型。

1. 正常迈步搬运可先试 Direct；固定站姿、负载引起恢复步的任务需要更真实的响应覆盖。
2. 用相同命令、起始状态、随机化和末端载荷比较，并在全身模型保留冻结 WBC 的最终评估。
3. 将仿真采样吞吐与任务成功、GPU 并发环境数、优化器开销分别报告。
4. 训练时可保留特权真值，但部署接口不能依赖无法取得的腿/力/DR 信息。
5. 先按留出载荷与不同任务验证迁移，再讨论实机；本文未完成真机验证。

## 工程实践

已有 G1 等 WBC 时，可将高层接口固定，用同一搬箱起点和随机载荷比较完整模型、直接浮动基和学习替身。记录 root command、实际 torso 响应、手误差、恢复步或任务失败，关注同一 command 的条件响应而非单纯追踪误差。真实机器人需有躯干高度估计（腿运动学或额外估计器），并测量执行频率。不要把仿真专用力矩发送给实际机器人。

## 局限与风险

本文结果只在 MuJoCo 完整机器人模型上做 sim-to-sim。它借用前期 [Humanoid Hanoi](./paper-notebook-humanoid-hanoi-investigating-shared-whole-body-c.md) 的已知真机迁移作为动机，不证明新技能或 FBC 的实机迁移。若上身响应依赖无法从上身历史推断的精确落脚位置，无腿模型不能保证拟合。扰动目前仅竖直方向；投掷、推动与精确控制脚不在范围。不公开完整参数、网络规模及代码，无法按本文独立复跑。

## 关联页面

- [全身控制](../concepts/whole-body-control.md)
- [浮动基动力学](../concepts/floating-base-dynamics.md)
- [动力学随机化](../concepts/domain-randomization.md)
- [全身移动操作](../tasks/loco-manipulation.md)
- [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)
- [Humanoid Hanoi](./paper-notebook-humanoid-hanoi-investigating-shared-whole-body-c.md)
- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文 v1 全文归档](../../sources/papers/floating-base-distillation-arxiv-2612-19425.md)

## 推荐继续阅读

- [HTML 原文](https://arxiv.org/html/2612.19425v1)
- [PDF 原文](https://arxiv.org/pdf/2612.19425v1)
