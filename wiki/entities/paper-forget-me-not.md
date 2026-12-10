---
type: entity
tags: [paper, tu-darmstadt, amazon-far, humanoid, locomotion, reinforcement-learning]
status: complete
updated: 2026-12-10
project_id: forget-me-not
arxiv: "2612.12774"
project: https://forget-me-not-rl.github.io/
code: https://github.com/amazon-far/forget-me-not
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/whole-body-motion-tracking.md
  - ../../roadmap/depth-perceptive-locomotion.md
sources:
  - ../../sources/papers/forget-me-not-arxiv-2612-12774.md
  - ../../sources/sites/forget-me-not.md
  - ../../sources/repos/forget-me-not.md
original:
  - ../../sources/papers/forget-me-not-arxiv-2612-12774.md
summary: "Forget-Me-Not 用定容注意力记忆与学习式里程计保留已离开视野的地形和障碍，在 Unitree G1 上验证倒退踏石、遮挡搬箱和长序列全身跟踪。"
---

# Forget-Me-Not：用大规模强化学习训练人形控制的长时视觉记忆 | Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

## 一句话定义

Forget-Me-Not 用前置深度相机建立带相对位姿的定容记忆，让人形机器人在视野离开地形或被箱体遮住后，仍能使用早先的观测控制全身动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| PPO | Proximal Policy Optimization | 用仿真交互训练控制策略 |
| GRU | Gated Recurrent Unit | 用本体状态估计平面位姿增量 |
| PD | Proportional–Derivative Control | 跟踪策略输出的关节位置目标 |
| POMDP | Partially Observable Markov Decision Process | 当前相机帧不足以确定场景与任务状态 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Nico Bohlinger、Jan Peters、Carmelo Sferrazza |
| 机构 | 达姆施塔特工业大学、亚马逊前沿人工智能与机器人团队（Amazon FAR） |
| 版本 | 2026-12-08，arXiv:2612.12774v1 |
| 载体 | Unitree G1，前置深度相机与本体感知 |

## 为什么重要

前向踏石时，最近几帧可能足够；原路倒退、抱箱遮挡和回碰旧障碍时，同一个位置可能早已离开视野。关键不只是记得观察过什么，还要推断它现在相对身体在哪。

## 核心机制

1. **用不同速率控制和记忆。** 10 Hz 路径把深度图、本体状态和任务命令编码为观测潜变量；Transformer-XL 用它查询记忆。50 Hz 残差路径读取更新的本体和命令，结合缓存的记忆输出预测关节目标，由 PD 跟踪。
2. **按注意力保留历史。** 200 项由最近 40 项和长期池 160 项组成。最近窗口移出的条目在池满后只有分数高于最弱长期条目才替换它。分数来自衰减累积的首层跨头注意力。长期池按实际年龄而非池中索引编码时间；PPO 重放记录的淘汰选择。跟踪任务在长回合中还保留至少一个超过 100 s 的条目（附录 A）。
3. **给历史观测加空间位置。** 本体里程计把旧条目的位姿变换至当前机体坐标。踏石任务由 GRU 直接预测位移和偏航增量；跟踪任务则以支撑足运动学估计为基准加学习式位移残差，偏航由角速度积分，再结合参考运动的增量计算相对参考位姿。这不是外部定位，也不消除累积误差。
4. **让记忆学到可用的量。** 训练用高程、速度等特权目标塑造记忆表示；非对称 critic 可使用真实仿真状态。512 步 rollout（10.24 s），跨 rollout 保留记忆但不跨边界反传；仅在回合重置时清空。

```mermaid
flowchart LR
  A["深度图、本体状态与命令"] --> B["10 Hz 观测编码与 Transformer-XL"]
  B --> C["首层注意力更新长期池；保留最近窗口"]
  C --> B
  D["本体状态"] --> E["GRU 里程计更新相对位姿标签"]
  E --> C
  A --> F["50 Hz 残差特征"]
  B --> G["缓存读出与残差特征合成关节目标"]
  F --> G
  G --> H["PD 执行"]
  B --> I["训练时预测高程等特权目标"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as YAML 与 task_presets.py
  participant R as experiments/run.py
  participant T as jax_env_trainer.py
  participant L as JAX rollout
  participant O as 本地检查点
  R->>C: 加载任务 YAML 并填入缺省项
  C-->>R: ExperimentConfig
  R->>T: train_jax_env(config, impl, num_devices)
  loop 每次训练迭代
    T->>L: collect_phase 采集配置指定的步数
    L-->>T: 返回 rollout 和续接状态
    T->>L: update_phase 更新策略
  end
  T->>O: 按训练配置保存模型
```

上图按固定提交的训练入口检查；不是对真机固件的时序复原。公开的 `experiments/eval.py` 另行加载检查点及保存的实验配置，按固定课程等级评估踏石并输出 JSON。

## 评测与对比

| 范围 | 作者报告 | 验收口径 |
| --- | --- | --- |
| 仿真无箱踏石 | 60 s 等待约 80%；固定等待 10 s 时，20 块石头超过 85% | 图 5a/b 分别变更等待时间和长度；训练上限为 30 s 和 10 块 |
| 仿真全身跟踪 | 10 min 空房中位水平漂移约 1.2 m，对照约 3.5–9 m；杂乱房间约 3.5 m | 图 5e/f；绕障偏离参考不等于跌倒 |
| 真实 G1 无箱踏石 | 10、30、60 s 等待各 5/5 | 同一之字形路线，完成以站回起点平台为准 |
| 真实 G1 遮挡与跟踪 | 小箱和高箱各 6/6；近 10 min 跟踪 3/3，终点水平漂移 22 ± 2 cm | 表 I；实际跟踪链 588.5 s，终点偏差不是整段平均误差 |
| 真实 G1 障碍记忆 | 5/5 | 箱体约离开视野 12–17 s；仿真 133.5 s 条件不可混为真机结果 |

## 结论

注意力筛选负责留住信息，相对位姿负责让旧观测仍可用；两者的收益不能用单一的记忆长度代表。

- 用固定 20 s Transformer-XL 和 GRU 作为公平基线，分别改变等待时长、路线长度及遮挡。
- 独立禁用长时条目或中和位姿标签，再看回程完成率；不要把辅助高程预测当作实际控制输入。
- 分开记回程完成、等待计时误差、存储率和末端漂移：附录 F 的 30 min 条目保留不等于 30 min 后可靠完成任务。
- 确认复现范围：论文每任务报告 8 张 L40S、50–65 h、约 252 亿环境步；这不是训练或实机复现的实测结果。

## 工程实践

[官方代码](https://github.com/amazon-far/forget-me-not)为 Apache-2.0，提供三类训练配置与踏石评估。配置显示物理 200 Hz、每四个物理步一条策略动作，Transformer 每五个控制步更新。安装脚本使用 Holosoma 子模块和 MuJoCo Warp 补丁；BONES-SEED 要自行按其许可取得。核对了入口及参数，未运行 GPU 训练、仿真或真机，未核实可下载的官方检查点或独立真机启动入口。

## 局限与风险

- 实验环境主要静态，不能把旧场景记忆外推到移动障碍或变动地形。
- 大幅延长等待会出现错过出发时机和累计位姿误差；即使条目仍在，也可能无法准确踏回。少量真机试验不能证明通用避障或安全性。

## 关联页面

- [人形机器人移动](../tasks/humanoid-locomotion.md)：从即时落脚扩展到回程复用观测。
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)：区分参考动作跟踪、水平漂移与绕障。
- [感知运动控制纵深路线](../../roadmap/depth-perceptive-locomotion.md)：Stage 3 离散地形与前视盲区。

## 参考来源

- [论文全文归档](../../sources/papers/forget-me-not-arxiv-2612-12774.md)
- [作者项目页归档](../../sources/sites/forget-me-not.md)
- [官方实现归档](../../sources/repos/forget-me-not.md)

## 推荐继续阅读

- [SOLE Searching](paper-sole-searching.md)：对照面向即时落脚的支撑概率和面向回程遮挡的长时视觉记忆。
