---
type: entity
project_id: instantacp
code: https://github.com/RoboticsResearchHubVN/instantACP
tags: [humanoid, locomotion, contact-planning, reinforcement-learning, world-model, unitree-g1]
status: complete
updated: 2026-11-30
summary: "instantACP 在同一可微世界模型训练框架中依次学习 G1 全身接触跟踪、注意力式接触规划和多地形目标到达，公开复现脚本与仿真记录。"
original:
  - ../../sources/repos/instantacp.md
sources:
  - ../../sources/repos/instantacp.md
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/model-based-rl.md
  - ../concepts/whole-body-control.md
  - ./paper-acp-humanoid-mobility.md
  - ./paper-supermimic.md
  - ./instantamp.md
---

# instantACP：可微世界模型中的人形接触规划 | Attention-Based Humanoid Contact Planning with a Differentiable World Model

## 一句话定义

instantACP 把地形扫描和目标转成脚、膝、手、肘、骨盆的接触目标，再用条件 [全身控制](../concepts/whole-body-control.md) 策略执行；它是基于 Vu Dinh Quang 实现的独立配方，不是 [ACP 论文](./paper-acp-humanoid-mobility.md) 的同一发布。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| ACP | Attention-based Contact Planner | 利用地形与目标预测身体接触 |
| EMA | Exponential Moving Average | 平滑策略参数用于检查点和评估 |
| BPTT | Backpropagation Through Time | 在学习到的动力学里反传策略梯度 |
| LSGAN | Least Squares Generative Adversarial Network | 目标到达阶段的动作风格判别 |

## 为什么重要

复杂 [人形移动](../tasks/humanoid-locomotion.md) 不只选足点。手、膝或骨盆接触时，规划器要知道下层跟踪器能实现什么。这个案例能分开看参考接触、规划器接触和脱离参考片段后的目标到达，也展示训练曲线变好并不保证离线轨迹评估变好。

## 核心原理

1. **Stage 1：接触跟踪。** 在箱体地形跟踪 296 段 PHP Parkour 动作的接触标注。用难例重置、起始相位抖动、微调时保留首帧重置缓解低位攀爬漏学。
2. **Stage 2：接触规划。** 先用跟踪器 rollout 离线拟合从高程扫描预测接触的规划器，再逐步把跟踪器的观测和奖励从参考标注切换到预测接触。分块求梯度降低显存；非有限值退出后可以从全量检查点恢复。
3. **Stage 3：目标到达。** 并行训练地形目标组与参考跟踪组；目标组两个 critic 取最小值作 bootstrap。成功回合为规划器补充 hindsight 标签；对部分参考样本保留原接触，并用深坑与掉落终止防止绕窄赛道走地面。评估的地形 seed 留出，不等于留出地形类别。

```mermaid
flowchart LR
  D["PHP Parkour 动作与接触标注"] --> T["Stage 1 接触跟踪器"]
  T --> P["Stage 2 离线规划器"]
  H["高程扫描"] --> P
  T --> C["规划器与跟踪器协同训练"]
  P --> C
  C --> G["Stage 3 地形目标与参考跟踪"]
  G --> L["成功回合 hindsight 接触"]
  L --> P
```

## 工程实践

用 PyTorch、mjlab 1.6.0、Warp 1.16.0 的已验证组合区分本项目与 [InstantAMP](./instantamp.md) 的 JAX 软件栈。准备脚本先下载并核对数据摘要，再生成接触标签及精修片段；复现脚本从 Stage 1 权重串好 Stage 2 和 Stage 3。训练阶段可以拆开验证，评估时应分别固定用哪种接触目标、终止窗、地形种子和每格回合数。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant S as scripts
  participant T as train_stage1
  participant P as train_planner_offline
  participant C as train_stage2
  participant G as train_stage3
  participant E as evaluate 与 evaluate_goal
  S->>T: 使用参考标注训练并微调跟踪器
  T-->>P: 提供跟踪器与仿真 rollout
  P-->>C: 提供离线规划器权重
  S->>C: 从 Stage 1 权重协同训练
  C-->>G: 从 Stage 2 检查点启动目标阶段
  loop 目标组与参考组
    G->>G: 仿真采集并拟合模型
    G->>G: 想象更新，成功回合重标接触
  end
  G-->>E: 分别评估片段与地形目标
```

### 作者报告的结果

| 阶段 | 指标与时间 | 证据边界 |
|---|---|---|
| 1 | 约 3.5 小时，归一化回报 0.874–0.886，失败 0–1/296 | 3 个种子；每段从首帧无噪声重放一次 |
| 2 | 规划接触回报 0.543，失败 1/296，约 0.4 小时离线 + 9.9 小时协同 | 1 个种子；原参考接触回报降到 0.546，对照硬件不同 |
| 3 | 训练地形 99.2%，留出地形实例 99.1%；训练约 8 小时 | 2 个种子继承同一个 Stage 2；每个种子每个地形设定 9×10×16=1440 回合 |

合计约 22 小时，单张 RTX 5090。阶段间任务、分数定义和样本不同，不宜用 0.543 与 99.1% 做纵向比较。

## 局限

作者明确尚未跑真机。3 cm 球形手部碰撞与真实手几何不同；Stage 2 存在发散，Stage 3 最窄踏脚石仍较难。代码仓公开评估日志，但此提交未包含运行所需策略检查点和动作数据；脚本生成检查点不等于已发权重。没有对 MuJoCo Warp 求导，想象梯度经学习到的模型传播。未在本次入库重新训练。

## 关联页面

- [ACP 原论文节点](./paper-acp-humanoid-mobility.md)：接触预测、高层规划和条件执行的原始设计。
- [SuperMimic](./paper-supermimic.md) 与 [基于模型的强化学习](../methods/model-based-rl.md)：理解训练方法而非推理接口。
- [InstantAMP](./instantamp.md)：独立的速度跟踪和起身案例。

## 参考来源

- [官方 README、源码与评估记录归档](../../sources/repos/instantacp.md)
- [ACP 论文归档](../../sources/papers/acp_arxiv_2610_31608.md)

## 推荐继续阅读

先读 [ACP 原论文节点](./paper-acp-humanoid-mobility.md) 区分原方法与工程实现，再看 [行为基础模型路线](../../roadmap/depth-bfm.md) 中的分层控制接口。
