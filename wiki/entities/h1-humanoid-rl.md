---
type: entity
project_id: h1-humanoid-rl
code: https://github.com/AndrewHrechyn/h1-humanoid-rl
weights: https://huggingface.co/Hre4ka/h1-humanoid-rl
repository_owner: AndrewHrechyn
tags: [repo, humanoid, locomotion, reinforcement-learning, ppo, domain-randomization, sim2sim, unitree-h1]
status: complete
updated: 2026-12-28
summary: "Andrew Hrechyn 在 RTX 5070 Ti Laptop 上用 Isaac Lab PPO 测试 H1 环境数、域随机化、0–40 ms 命令延迟，发布 ONNX 与三种训练组日志；60 ms MuJoCo 测试结果是仿真，不是真机。"
original:
  - ../../sources/repos/andrewhrechyn-h1-humanoid-rl.md
sources:
  - ../../sources/repos/andrewhrechyn-h1-humanoid-rl.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/sim2real-transfer-workflow.md
  - ../concepts/domain-randomization.md
  - ./isaac-lab.md
  - ./mujoco.md
---

# H1 Humanoid Locomotion with Massively Parallel RL

[官方代码](https://github.com/AndrewHrechyn/h1-humanoid-rl) · [公开模型](https://huggingface.co/Hre4ka/h1-humanoid-rl) · [作者实验记录](https://github.com/AndrewHrechyn/h1-humanoid-rl/tree/77f5ee04610f70dab61f1c94aea465888a71374d/results)

## 一句话定义

以 Isaac Lab 中 Unitree H1 的速度跟踪 PPO 为实验平台，比较并行环境数与样本预算，并通过物理随机化和命令延迟随机化增强策略；把同一策略导出至纯 MuJoCo 做 sim-to-sim 测试。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| PPO | Proximal Policy Optimization | 近端策略优化 |
| DR | Domain Randomization | 训练时随机化动力学/延迟 |
| PD | Proportional-Derivative | 位置目标的底层比例-微分控制 |
| GAE | Generalized Advantage Estimation | 广义优势估计 |
| ONNX | Open Neural Network Exchange | 仅导出 actor 的推理格式 |

## 核心信息

| 项目 | 配置或开放情况 |
|---|---|
| 作者/许可 | Andrew Hrechyn；MIT，Isaac Lab 配置与 Unitree/Menagerie 资产分别 BSD-3-Clause |
| 固定代码版本 | `77f5ee04610f70dab61f1c94aea465888a71374d` |
| 平台 | 作者 Windows 11、Isaac Lab 3.x、Isaac Sim 6.2.0、rsl_rl 5.5.1、PyTorch 2.11、Python 3.12、RTX 5070 Ti Laptop GPU 12GB |
| 任务 | H1 19 关节速度跟踪，平地控制目标前进 0–1 m/s、yaw ±1 rad/s；20 s episode |
| 时序 | 训练 physics dt=5 ms、decimation=4、策略 50 Hz；MuJoCo dt=2.5 ms、decimation=8、策略仍为 50 Hz |
| 网络 | 平地 actor/critic 128-128-128 ELU，69→19 actor；PPO 24 step/env/iter、5 epochs×4 mini-batches |
| 公开产物 | 9 个 500-iteration 权重/ONNX、训练配置及日志；2000-iteration、负载、粗糙地形与楼梯权重尚未发布 |
| 现实验证 | 作者仅在仿真验证，无真实 H1 控制循环或状态估计实施证据 |

## 为什么重要

它以相同 PPO 任务分离训练迭代、总经验与 GPU 墙钟时间，并把延迟量化到物理步而非把 sim-to-sim 演示误称为真机鲁棒性。

## 核心原理

```mermaid
flowchart TD
    A["Isaac Lab H1 环境批量采样"] --> B["本体状态、速度命令与上一动作"]
    B --> C["PPO actor: 69 到 19"]
    C --> D["关节目标：默认姿态 + 0.5 × action"]
    D --> E["训练延迟缓冲：0 到 8 个物理步"]
    E --> F["PD + 物理仿真"]
    F --> G["奖励与 GAE"]
    G --> H["PPO 更新"]
    H --> C
    C --> I["导出 ONNX actor"]
    I --> J["另一 H1 模型：MuJoCo CPU 复测"]
```

- **输入输出对齐：** `obs` float32 [1,69] 由 pelvis 质心线速度 3、角速度 3、投影重力 3、指令 3、19 关节角减默认姿态、19 关节速度、19 上次原始动作组成；输出 [1,19] 关节目标增量。MuJoCo 按关节名称映射 XML 地址，PD 计算力矩，并对执行器额定控制范围裁剪。
- **延迟建模：** `DelayedJointPositionAction` 基于 Isaac Lab `DelayBuffer`，每环境 reset 后抽样、episode 中恒定，`hold_prob=1.0`；`apply_actions` 每物理步调用，0–8×5 ms=0–40 ms；策略看不到该延迟值。纯 MuJoCo 通过 deque 每 2.5 ms 入队，60 ms 对应 24 步，**延迟关节位置目标而非所有观测或电机力矩**，PD 仍读取当前状态。
- **DR：** stock 已有 torso mass ×0.8–1.25、观测噪声和≤0.5 m/s 扰动；新增脚摩擦 0.3–1.25、躯干 CoM 偏移、PD gain ×0.8–1.2、≤1 m/s 推动。作者指出此 Newton/MuJoCo-Warp 设置取两接触面摩擦最大值，故地面降至 0.05，避免脚摩擦随机化被地面 1.0 覆盖。弱电机测试实际是同比缩放刚度/阻尼，不等同转矩常数退化。

## 实验结果

### 并行规模

每组 500 PPO iterations，种子 42、1、2，末 10 iterations 平均后再跨种子汇总（作者结果；`configs/rsl_rl_ppo_cfg.py`, `results/summary.md`）。

| 并行数 | transitions | reward | 末期跌倒率 | 训练时间 |
|---:|---:|---:|---:|---:|
| 64 | 0.768 M | −4.9±0.1 | 100% | 4.8±1.7 min |
| 256 | 3.072 M | −5.6±0.4 | 100% | 4.3±0.1 min |
| 1024 | 12.288 M | 24.7±0.8 | 2±1% | 4.6 min |
| 2048 | 24.576 M | 28.7±0.4 | 1% | 5.1 min |
| 4096 | 49.152 M | 31.9±0.2 | 四舍五入 0% | 6.3±0.4 min |

训练中的跌倒率按躯干接触终止统计；不是独立评估成功率。停止跌倒判据是平滑平均 episode 长度首次达到 900/1000 steps，1024/2048/4096 约第164/122/99 iter。**1024 不是通用临界值**：固定迭代导致总经验不同；256×2000 iter 同样 12.288 M transitions，3 seeds 均学会走路，但 reward 17–22 低于 1024×500 的 24.7。1024 最省样本（约4 M），4096 在作者 GPU 实时时间更优（约140.6k env steps/s），不能外推到 RTX 3070。64 的一个 seed 开 viewer，4096 的 seed42 有一次 51s stall。

### 仿真延迟鲁棒性

Isaac Lab 评估每个 policy 每条件 512 robots、20s、3 训练 seeds；速度误差仅统计未倒且未 reset 样本。

| 条件 | Baseline | DR | DR + delay |
|---|---:|---:|---:|
| 40 ms 跌倒率 | 98.5±2.1% | 93.8±6.4% | 0.1±0.1% |
| 60 ms 跌倒率 | 100% | 100% | 0.7±0.8% |
| gain ×0.7 | 5.6±3.8% | 0.3±0.1% | 7.3±5.3% |
| 摩擦 0.15 | 99.4±0.3% | 89.6±3.6% | 87.8±3.0% |

独立复算 `robustness_delay.json`：DR+delay 40 ms 共 1/1536 倒、60 ms 共 11/1536 倒，均值和样本标准差与报告的小数精度一致。

纯 MuJoCo 用 Menagerie H1（不同足部接触、力矩上限、关节阻尼）；每模型 20 个随机速度指令 20s、3 seeds，共每组60 episodes、**无 pushes**。跌倒判据是 pelvis 相对地面高度<0.6 m 或姿态矩阵 z 分量<0.5；与 Isaac Lab 躯干接触不同。40 ms 基线/DR/DR+delay 分别 41/60、43/60、0/60；60 ms 为 60/60、60/60、0/60。0/60 不代表真实失效率为零。训练物理后端亦为 Newton/MuJoCo-Warp，因此非独立完全异构物理验证。

### 其他同仓实验

作者还报告 2000-iteration 背包 0–25 kg（20% 不加载，站立指令从2%提高至20%）；MuJoCo 背包策略 1440 episodes 无跌倒，包含30 kg OOD，但另一次较小测试出现跌倒；未单独消融负载和站立指令。再在盲走崎岖地形续训500 iter；20kg、16cm 方块地形跌倒率92%→10%，40%下坡仍37%。楼梯从头训练2000 iter，17×11 高度图 (187D) 对比盲走；20kg、18cm向上10阶/20s完赛率 12%→70%，三个高度图 seed 80/82/48%，并有一训练 NaN 后复跑。高度图来自准确模拟地形，非真实相机/雷达。只公开首轮9个平地权重，不能直接重放后续全部报告。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant P as ONNX actor
    participant Q as target queue
    participant M as PD motor
    participant S as MuJoCo
    S->>P: 69 维 obs（每 20 ms）
    P->>Q: 默认位姿 + 0.5 动作
    loop 8 个 2.5 ms 物理步
        Q->>M: 入队并取延迟目标
        S->>M: 当前 q、dq
        M->>S: 裁剪后的 PD torque
    end
    S-->>P: 下一控制步状态
```

## 工程实践

作者公开 `train.py`、`sweep.py`（调用 Isaac Lab 原生 PPO training entrypoint）、`eval_robustness.py`（分区并行仿真）、`export_onnx.py`（提取只读 actor）、`play_mujoco.py` 与评测脚本及日志。先在 CPU 做固定 ONNX/关节序/输入维度检查，再开展 0/20/40/60 ms 同条件重复测试。只在模拟里测试延迟队列，真机仍要单独测量命令下发/反馈时戳、反馈新鲜度、控制期 deadline、尖峰和连续漏周期。

本次核验：26 个 Python 源文件 AST 可解析；复算各规模 transitions、延迟测试计数及跨 seed 均值/样本标准差（见归档）；未运行 GPU 训练或机器人真机测试。

## 局限与风险

- 不是论文，不含独立第三方复现，也未验证真实 H1。真实部署需状态估计（尤其 base linear velocity）、SDK 观测/关节映射、通信延迟和安全策略。
- 延迟模型为 episode 内恒定 action target delay，不能证明动态网络抖动、丢包、测量延迟或 60 ms 双向时延也安全。
- 模型不能抗极低摩擦；DR+delay 在弱增益评估有退步。仅据 500 iterations 的结果断言所有任务需 1024 环境属于过度推断。
- 记录表与检查点公开不等于作者所有训练阶段均可复现。

## 结论

该仓库适合当作人形 PPO 并行环境吞吐与 Sim2Sim 延迟适配的教学对照实证。

- 固定迭代数与固定交互样本数应分别比较。
- 50 Hz 策略之下 5 ms/2.5 ms 物理步与延迟缓冲应单独对齐。
- 60 ms 结果应保留仿真、20s、60 episodes/组、无外部推扰的限定。
- 报告每组多种子、原始计数、成功与失败域，而非只展示单次 demo。
- 将真机验证、闭环稳定、安全验收独立记录。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)
- [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)
- [Domain Randomization](../concepts/domain-randomization.md)
- [Isaac Lab](./isaac-lab.md)
- [MuJoCo](./mujoco.md)

## 参考来源

[固定源码与实验记录核查](../../sources/repos/andrewhrechyn-h1-humanoid-rl.md)。

## 推荐继续阅读

- [强化学习](../methods/reinforcement-learning.md)：PPO、样本预算与并行吞吐
- [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)：模型/接口/时序到真实系统的验证边界
