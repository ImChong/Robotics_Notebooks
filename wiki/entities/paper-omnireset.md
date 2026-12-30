---
type: entity
project_id: omnireset
tags: [paper, reinforcement-learning, manipulation, sim2real, curriculum-learning, uw, nvidia, microsoft]
status: complete
updated: 2026-12-29
arxiv: "2603.15789"
project: https://weirdlabuw.github.io/omnireset/
code: https://github.com/UW-Lab/UWLab
code_scope: "OmniReset: manipulation/omnireset/config/ur7e_robotiq_2f85 与 reset state 工具"
project_distinction: "ICLR 2026 的初始状态覆盖方法；SGS CoRL 2026 是在另一个 NIST 任务模块按成功率调度采样。"
original: ../../sources/papers/omnireset_arxiv_2603_15789.md
related:
  - ./paper-sgs-2610-12465.md
  - ./isaac-lab.md
  - ./newton-physics.md
  - ../methods/reinforcement-learning.md
  - ../methods/dagger.md
  - ../tasks/manipulation.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/omnireset_arxiv_2603_15789.md
  - ../../sources/repos/uwlab-newton-2-1.md
summary: "OmniReset：四类接触相关初态缓存使 PPO 从近目标到全任务自然学习，ICLR 2026；UWLab 2.1 Newton 版本发布 6 个 UR7e 状态专家及 3 个 RGB DAgger 学生。"
---

# OmniReset：用初态覆盖解锁长时程接触丰富操作

## 一句话定义

不是让 RL 从随机探索中碰运气找到首次成功，而是直接覆盖靠近、启动接触、稳定抓握和近目标状态，让价值函数在宽分布中逐步传播，策略自己串起操作过程。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 交互优化策略 |
| PPO | Proximal Policy Optimization | 大批量 on-policy 更新 |
| OSC | Operational Space Control | 末端位姿到控制 |
| DAgger | Dataset Aggregation | 视觉学生滚动蒸馏 |
| SDF | Signed Distance Field | 精细接触几何 |
| SGS | Success-Guided Sampling | 前沿成功率采样 |

## 为什么重要

奖励稀疏、接触路径狭窄时，更多并行环境可能只是重复低价值探索。用可验证的中间初态提供成功信号，比依赖逐任务示范或手写阶段更容易扩大训练规模。

## 核心信息

| 字段 | 值 |
|---|---|
| 机构 | 华盛顿大学（University of Washington）、NVIDIA、微软研究院（Microsoft Research） |
| 论文 | ICLR 2026 / arXiv:2603.15789v3 |
| 最新实现 | UWLab 2.1.2（2026-12-27），BSD-3-Clause |
| 资料 | [论文归档](../../sources/papers/omnireset_arxiv_2603_15789.md) · [官方代码版本核查](../../sources/repos/uwlab-newton-2-1.md) |

## 核心原理与流程总览

给定目标物、目标配置、工作空间，采样可行接触状态；拒绝碰撞不合法的 reset，统一缓存。四类初态跨阶段分布，但没有示范轨迹或手写技能顺序。原论文均匀采样，SGS 则改变 reset 权重而非生成状态。PPO 仍使用通用成功/距离/接近/正则/终止奖励；大批量减少遗忘，近目标成功不等于全流程成功。

```mermaid
flowchart LR
  obj["物体、目标与工作空间"] --> bank["四类 reset 候选"]
  bank --> valid["碰撞过滤及仿真稳定"]
  valid --> cache["GPU 状态库"]
  cache --> ppo["PPO 专家"]
  ppo --> vision["视觉学生"]
  vision --> robot["校准后的真实 UR7e"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as record_reset_states
  participant B as Reset bank
  participant T as rsl_rl/train.py
  participant E as AssemblyNewtonEnv
  participant P as PPO or DAgger runner
  participant V as play.py
  R->>B: Generate validated reset states
  T->>E: gym.make registered task
  E->>B: Load reset states
  T->>P: Configure runner and teacher if required
  P->>E: Step action and collect observations
  E-->>P: Reward and termination or RGB observation
  P->>P: Update and save checkpoint
  V->>P: Load trained checkpoint
  V-->>V: Export policy.pt and policy.onnx
```

固定源码任务注册指向 AssemblyNewtonEnv；官方真实机器人评估位于独立 diffusion_policy 仓，见版本归档。图表达公开实现入口，并非本地真机运行日志。

## 实验结果与版本迁移

原论文 §5 Table 1，插销/桌腿/抽屉的真机成功率分别 85.37/56.36/15.38%，首次成功仅 21.95/43.64/5.77%。状态专家仿真 94.97/93.94/89.60%；视觉学生仿真 55.45/43.69/84.00%。UR7e 连续评估含自动脱困；不是每次抓取都成功。

### 2026-12-21 UWLab 2.1 发布

[官方发布说明](https://github.com/UW-Lab/UWLab/releases/tag/v2.1.0)将原有 PhysX 任务迁移到 Isaac Lab 3.1 / Newton MJWarp，当前仓库 VERSION 2.1.2。与 SGS 共 12 个状态专家、6 个视觉学生。OmniReset 六任务 Peg、Leg、Drawer、Cube、Cupcake、Rectangle；每任务 4 GPU，每卡 16384 env（推荐 48GB），三项视觉学生每卡512、2 GPU。固定 HF 文件核验权重存在。

| 吞吐任务 | PhysX env steps/s | Newton env steps/s |
|---|---:|---:|
| Peg | 24800 | 80000 |
| Cube | 38700 | 163700 |
| Leg | 7200 | 20500 |

官方称约3倍，三项复算 3.23 / 4.23 / 2.85 倍（对应已训练权重、16384环境），并非12项全训练加速。发布表六专家仿真 99.4/99.7/95.6/99.8/98.9/99.7%；三个视觉学生 94.2/93.9/92.3%。不是新版本真机成功率。

## 与示范基线和 SGS 对比

论文将 OmniReset 视觉学生的连续运行结果与 100 条真机示范训练的 BC 策略比较。BC 在插销、桌腿和抽屉上的成功率分别为 2.44%、1.82% 和 1.92%。这组结果比较的是整套训练流程。

[SGS](./paper-sgs-2610-12465.md) 根据成功率调整已有初态的采样频率。OmniReset 的四类接触相关初态决定了可用于训练的状态范围。

## 工程实践

- 原方案 3 相机离线蒸馏（80k轨迹）转为 OVRTX 双相机 DAgger（腕部 D415、侧面 D435）；新模型和旧 reset/权重不互换。
- 新仿真配置 dt=0.01s、decimation=10，策略10Hz；原论文真机 OSC 500Hz、端到端约40ms；不能把仿真频率直接当作真机环频率。
- 先验证 FK、系统辨识、碰撞几何、相机外参，再评价真机迁移。代码与权重已开放，部署依赖独立仓库和实际硬件。
- CPU 辅助断言及70个源码文件 AST 已核查；没有执行 GPU 演算或真机复现。

## 结论

初态覆盖与自适应分配是两个正交的杠杆：前者扩大可学习行为，后者集中采样预算。

- 比较 near-goal 与 reaching 分布的成功率，不能只检查后半段。
- 对照 reset bank、随机化、控制接口与评估口径后，才解释算法差异。
- 旧论文真机数据与新版本仿真吞吐、发布成功率分开保留。
- 资源不足时优先单环境权重回放；完整训练需多卡，不能以 8GB 显卡复现承诺代替验证。

## 局限

论文涉及刚体目标物、单臂和平行夹爪；复杂非凸几何和双臂仍待研究。真机任务仅三个，抽屉成功率尤其有限；环境固定、自动恢复及排除规则影响指标。新版本仅六个视觉学生，未提供12项完整真机评测；公开资产许可需分别核对。

## 关联页面

- [SGS](./paper-sgs-2610-12465.md)
- [Isaac Lab](./isaac-lab.md) · [Newton](./newton-physics.md)
- [强化学习](../methods/reinforcement-learning.md) · [DAgger](../methods/dagger.md)
- [操作任务](../tasks/manipulation.md) · [Sim2Real](../concepts/sim2real.md)
- [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文全文归档](../../sources/papers/omnireset_arxiv_2603_15789.md)
- [UWLab 发布及源码归档](../../sources/repos/uwlab-newton-2-1.md)

## 推荐继续阅读

- [OmniReset 官方指南](https://uw-lab.github.io/UWLab/main/source/publications/omnireset/index.html)
- [SGS 官方指南](https://uw-lab.github.io/UWLab/main/source/publications/sgs/index.html)
