---
type: entity
project_id: watch-your-step-humanoid-locomotion
tags: [paper, humanoid, locomotion, perception, reinforcement-learning, unitree-g1, ethz]
status: complete
updated: 2026-12-03
arxiv: "2610.29612"
project: https://leggedrobotics.github.io/watch-your-step/
code: https://github.com/leggedrobotics/foothold-prediction-model
institutions: [ethz]
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/locomotion.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../methods/ppo.md
  - ./unitree-g1.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
original:
  - ../../sources/papers/watch_your_step_arxiv_2610_29612.md
sources:
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md
  - ../../sources/papers/watch_your_step_arxiv_2610_29612.md
  - ../../sources/sites/watch-your-step.md
  - ../../sources/repos/foothold-prediction-model.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
summary: "用本体感觉预测未来两个足点，再按足点裁剪高程图输入；官方代码提供 Unitree G1（29 DoF）Isaac Lab 训练和评估入口。"
---

# Watch Your Step: Anticipated Perception for Humanoid Locomotion｜面向人形机器人行走的预判式地形感知

## 一句话定义

**Watch Your Step**（*Anticipated Perception for Humanoid Locomotion*）由 ETH Zürich Robotic Systems Lab 提出：先用本体感觉和速度指令预测未来落脚点，再只向行走策略提供落脚点附近的地形高程 patch，让感知聚焦在即将影响动作的区域。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FPM | Foothold Prediction Model | 从本体感觉和速度指令预测未来足点的模型 |
| PPO | Proximal Policy Optimization | 官方仓库提供的策略优化配置 |
| DoF | Degrees of Freedom | G1 仿真模型为 29 自由度 |
| USD | Universal Scene Description | 仓库中的 G1 仿真资产格式 |

## 为什么重要

稠密高程图包含大量与当前落脚决策无关的信息。传统做法让编码器或策略从完整地图中自行学习相关区域；该工作在策略输入前用预测足点筛选局部地形，使策略学习负担更集中。

论文报告，在达到给定地形难度时，该方法约需完整地图策略三分之一的训练迭代；在足点稀疏的地形、狭窄围墙走廊和未见地形上优于完整地图策略，并以更低训练成本达到与注意力编码器相当的表现。

## 核心原理

FPM 只读取本体感觉和速度指令，不读取地形图；它预测未来两个落脚点。系统在 elevation map 上围绕这些位置采样小块 patch，再把局部高度信息送入 locomotion policy。策略和 FPM 交替训练，FPM 周期性利用策略的新 rollout 更新，使预测足点随步态成熟而调整。FPM **不是**地形可行性规划器，也不把预测坐标作为强制跟踪目标；策略仍能根据 patch 调整脚步。

- **感知接口（§II、§III-A/B）：** 29 DoF G1 的 70 维状态输入 FPM，输出当前基座坐标系中的两个平面足点。对 33×21 高程图以 5 cm 间距分别取 7×7 格，最近格取整并在边界截取索引。Actor 获得 98 个高度和 4 个足点坐标，共 102 个地形相关输入；加上 70 维状态与 29 维上一拍动作得到 201 维观测。非对称 Critic 训练时仍读完整地图，所以不是免建图方法。
- **交替训练（算法 1、表 I）：** 先用基座下两个固定点训练 500 次 PPO 迭代；此后周期性记录本体状态、触地标志和姿态，用未来两个实际触地事件标注，剔除跨终止的标签窗口。每次按约 50 万条 transition 采集，从头拟合 FPM 25 个 epoch（Huber 损失），再换入观测链。论文仿真物理步为 200 Hz，策略为 50 Hz。

### 流程总览

```mermaid
flowchart LR
  proprio["本体感觉 + 速度指令"] --> fpm["FPM 预测未来两个足点"]
  map["机器人中心高程图"] --> crop["围绕预测足点裁剪局部 patch"]
  fpm --> crop
  crop --> policy["行走策略"]
  proprio --> policy
  policy --> action["关节动作"]
  policy -. "新 rollout 定期重训" .-> fpm
```

### 训练与评测配置（官方仓库）

| 项目 | README 所示内容 |
|------|----------------|
| 仿真平台 | Isaac Sim 5.1、Isaac Lab 2.3.0 |
| 机器人 | Unitree G1，29 DoF |
| 强化学习配置 | PPO 配置位于 `fpm/agents/` |
| FPM 更新 | 前 500 次迭代使用固定足点；之后每 500 次迭代用当前策略的 5×10^5 条 transition 重训 |
| 入口 | `scripts/train.py`、`scripts/play.py`、`scripts/validate_locomotion.py`、`scripts/validate_corridor.py`、`scripts/validate_foot_pred.py` |
| 依赖 | Isaac Sim 5.1、Isaac Lab 2.3.0、`rsl-rl-lib==3.3.0` |

## 工程实践

在 Isaac Lab 环境可用 `scripts/play.py --show_footholds` 检查预测足点和 patch 对齐，再分别用官方走廊、通用行走和足点预测脚本做仿真对照。固定地形配置与随机种子，分别记预测距离误差、方向位移比、跌倒率。仓库 `demo/` 的配对权重是演示版，不是论文最终策略，也不是完整真机部署套件。

## 源码运行时序图

对齐 [`leggedrobotics/foothold-prediction-model`](https://github.com/leggedrobotics/foothold-prediction-model)（`284555bd`）：

```mermaid
sequenceDiagram
  autonumber
  participant Runner as "PPO OnPolicyRunner"
  participant Env as "Isaac Lab G1 环境"
  participant Scan as "foothold_scan"
  participant Sup as "FootPredictionSupervisor"
  Runner->>Env: 发送关节位置偏移
  Env->>Scan: 计算本拍地形观测
  Scan->>Sup: pre_step 检查采集与重训窗口
  opt 重训窗口采集结束
    Sup->>Sup: 标注未来触地并从头拟合，导出 TorchScript
    Sup-->>Scan: 提供新模型路径
  end
  Scan->>Scan: 按需重载 FPM，预测两足点并查询高程图
  Scan-->>Env: 两个坐标与高度片区拼接
  Env-->>Runner: 返回观测与 rollout 数据
```

上述时序按[官方源码固定版本](../../sources/repos/foothold-prediction-model.md)核对。本次未运行仿真或真机。

## 实验与评测

- **课程推进（图 3）：** 五个训练种子均值达到地形等级 5，FPM 用约 7.5k 次迭代，完整高程图 HM 用 26.1k，HM CNN 用 25.2k，AME2 用 20.0k。约 3.5 倍只指相对 HM 的迭代数比，不是端到端墙钟加速。
- **仿真越障（表 II）：** 走廊稀疏地形的指令方向位移比为 74.2%，HM 为 42.7%；阶梯走廊则是 FPM 85.6%、HM 93.8%。论文在该表称其为成功率，定义是实际走过的指令方向距离除以指令全回合应走距离，**不是成功回合占比**。未见地形行走组 FPM 83.1%、AME2 83.6%；跌倒率分别为 5.2%、5.5%。
- **预测消融（表 III、图 5）：** 同样输出两个点，把最近一次落点与未来第一步配对，稀疏走廊指标为 62.2%；用未来第二、第三步则是 52.7%，且第三步预测误差约 22 cm。
- **真机迁移（§IV-C、图 4）：** Unitree G1 展示未见的 0.55 m 沟隙和 0.6 m 下落，以及户外连续 18 级楼梯。论文未为这些展示给出逐任务重复试验成功率，不能用表 II 的仿真指标替代。

## 与其他工作对比

| 路线 | 地形信息处理 | 主要取舍 |
|------|--------------|----------|
| 完整地图输入 | 把稠密高程图交给策略或编码器 | 保留全图信息，但要让模型自行学习关注区域 |
| 注意力式地图编码 | 学习对地图区域加权 | 可表达全局关注，但论文指出训练成本更高 |
| Watch Your Step | 根据预测足点裁剪局部 patch | 先验聚焦下一步相关区域，减少输入冗余；依赖 FPM 足点预测质量 |

## 局限与风险

- **预测偏差会影响采样位置：** FPM 若把未来落脚点预测错，局部 patch 可能遗漏实际相关地形。
- **局部观察有信息边界：** 只看足点周围 patch 并不等价于拥有完整全局地图；侧向进入的障碍可能迟到或完全不进入 patch，论文中平行于行进方向的走廊墙并未验证这种情况。
- **复现环境要求：** 官方 README 指定 Isaac Sim 5.1、Isaac Lab 2.3.0 和对应 RSL-RL 版本；切换版本需重新验证。
- **真机结论来源：** 论文 §IV-C 展示零样本迁移；仓库公开的运行脚本和资产以仿真训练、播放和验证为主，不能仅据仓库结构推断完整真机部署栈已公开。

## 结论

**该工作的关键取舍是把地形感知从“压缩整张地图”改为“先预测落脚点、再读取局部地图”，以任务相关输入换取训练效率和泛化表现。**

1. **优先复现闭环：** 同时理解 FPM 与 locomotion policy 的交替更新，单独训练一个足点预测器不足以复现论文方法。
2. **读取效率数据：** 约三分之一指达到给定地形难度所需的训练迭代，不直接代表相同比例的实际耗时。
3. **检查走廊与稀疏落脚：** 这些场景是局部足点信息相对完整地图的关键对照情形。
4. **区分发布边界：** 仿真训练与验证代码已发布；真机结果见论文，不要把它误读为仓库提供了完整硬件部署软件。
5. **跟踪足点误差：** 复现时同时看足点预测误差与策略任务成功率，避免只用最终回报定位问题。

## 关联页面

- [Locomotion](../tasks/locomotion.md)
- [台阶与障碍感知行走](../tasks/stair-obstacle-perceptive-locomotion.md)
- [PPO](../methods/ppo.md)
- [Unitree G1](./unitree-g1.md)

- [机器人视觉感知栈选型闭环知识链](../queries/robot-perception-stack-selection-loop.md) — 足点预测用于筛选与当前步态相关的地形感知输入。

## 参考来源

- [论文全文通读归档：Watch Your Step](../../sources/papers/watch_your_step_arxiv_2610_29612.md)
- [项目页归档](../../sources/sites/watch-your-step.md)
- [官方代码仓库归档](../../sources/repos/foothold-prediction-model.md)

## 推荐继续阅读

- [arXiv v1 全文](https://arxiv.org/html/2610.29612v1)
- [官方训练与评估代码](https://github.com/leggedrobotics/foothold-prediction-model)
- [感知越障纵深路线](../../roadmap/depth-perceptive-locomotion.md)
