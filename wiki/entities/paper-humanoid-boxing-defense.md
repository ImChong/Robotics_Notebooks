---
type: entity
project_id: humanoid-boxing-defense
tags: [paper, mit, humanoid, whole-body-control, reinforcement-learning, safe-rl]
status: complete
updated: 2026-12-10
arxiv: "2612.08611"
project: "https://azizanlab.github.io/humanoid-boxing-defense/"
summary: "MIT 将视觉闪避和站姿恢复定义为同一安全到达任务。Unitree G1 在 25 次实验室试验中完成 19 次；0.37 秒是最短预计接触时间，不是推理或反应延迟。"
original: ../../sources/papers/humanoid-boxing-defense-arxiv-2612-08611.md
sources:
  - ../../sources/papers/humanoid-boxing-defense-arxiv-2612-08611.md
related:
  - ../methods/safe-rl.md
  - ../methods/reinforcement-learning.md
  - ../tasks/humanoid-locomotion.md
institutions:
  - mit
---

# 人形机器人视觉闪避与快速姿态恢复 | Vision-Based Punch Evasion and Rapid Stance Recovery for Humanoid Boxing Defense

## 一句话定义

把躲开动态障碍并重新站稳定义成同一个全身控制任务：只有过程中未触发失败、最后确实恢复站姿的轨迹才记为成功。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| TTC | Time-to-Contact | 外部物体预计接触初始位置之前的可用时间，不是反应延迟 |
| RL | Reinforcement Learning | 从仿真交互结果学习控制策略 |
| LQR | Linear Quadratic Regulator | 站姿恢复量的二次型来源 |
| MLP | Multilayer Perceptron | 站立与残差策略采用的网络类型 |

## 为什么重要

评估反应式全身控制时，避开一次障碍并不代表动作已经结束。把站姿恢复纳入同一次试验，可以发现只优化瞬时避障所掩盖的失衡。

## 核心原理

- **训练目标：** 采用 reach-avoid 的安全到达价值，先失败或一直没恢复都不计成功；在成功轨迹中奖励更早的恢复。与 [安全强化学习](../methods/safe-rl.md) 中把风险写成额外惩罚的路线不同，此处先由仿真判定是否满足完整结果。
- **部署接口：** 机载深度历史与本体感知进入残差策略；冻结站立策略提供名义关节目标。训练 critic 能看到部署端没有的仿真真值。并非先部署单独的闪避控制器，再等外部裁判切回站立控制器。
- **参考动作的边界：** 不用指定的防御动作当机器人跟踪目标，不等于仿真没有动作数据。这个例子关心 [人形机器人移动](../tasks/humanoid-locomotion.md) 在短时扰动中的动态平衡，与通用环境导航不是同一任务。

## 流程总览

```mermaid
flowchart LR
    A["机载深度历史与本体感知"] --> B["残差策略"]
    C["冻结的站立策略"] --> D["全身关节目标"]
    B --> D
    D --> E["仿真或真机运动"]
    E --> A
    E --> F["仅训练：仿真判定失败与恢复"]
    F --> G["安全到达价值更新"]
    G --> B
```

## 工程实践

**源码运行时序图不适用。** 官方项目页有视频和图表，代码链接标为待发布，未核实官方可运行实现或公开权重。上图仅据论文说明数据流，不表示已复现。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 麻省理工学院（MIT），项目主页标注 LIDS |
| 作者 | Kai S. Yun、Andrea Goertzen、Zeyang Li、Sunbochen Tang、Navid Azizan |
| 发布 | 2026-12-05，arXiv v1 |

## 实验与评测

| 评测 | 安全到达结果 | 读法 |
| --- | --- | --- |
| 训练条件匹配仿真 | 96.75%，2,000 回合 | 论文摘要四舍五入为 96.8%；仅计完整达标 |
| 真机 TTC 分布匹配仿真 | 78.85%，2,000 回合 | 与训练匹配评测不是同一个条件 |
| G1 实验室真机 | 19/25（76%） | 4 次间隙不足、2 次跌倒；不是通用安全验证 |

## 结论

- **把看见、避开和站稳分开量。** 成功必须满足过程约束与最终站姿，不能用单帧避开代替。
- **0.37 秒不是反应耗时。** 论文从视频估算最短预计接触时间；另报 19 次真机成功中的恢复中位数为 0.47 秒，计时起点不同。
- **不要把仿真恢复延迟写成真机延迟。** 仿真使用首次到达，真机视频要求近直立姿态维持 0.5 秒；这些测量标准不相同。
- **留出部署裕量。** 真机是窄场景小样本，视觉依赖特定手套的深度，实验仍发生跌倒；不是安全认证。

## 与其他工作对比

- 与 [safe-rl](../methods/safe-rl.md)、[reinforcement-learning](../methods/reinforcement-learning.md)、[humanoid-locomotion](../tasks/humanoid-locomotion.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限与风险

真机只验证少量受控试验，部署感知并不理解整个动态场景。论文结果不能外推到任意物体、相机遮挡或人机共用空间。

## 关联页面

- [安全强化学习](../methods/safe-rl.md)
- [强化学习](../methods/reinforcement-learning.md)
- [人形机器人移动](../tasks/humanoid-locomotion.md)

## 参考来源

- [论文 v1 通读与指标核对](../../sources/papers/humanoid-boxing-defense-arxiv-2612-08611.md)

## 推荐继续阅读

- [MIT Azizan Lab 官方项目页与演示](https://azizanlab.github.io/humanoid-boxing-defense/)
