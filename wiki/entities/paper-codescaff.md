---
type: entity
project_id: codescaff
tags: [paper, reinforcement-learning, dagger, sim2real, bimanual, university-of-sydney]
status: complete
updated: 2027-01-02
arxiv: "2612.16912"
project: https://123qwedsa123.github.io/CodeScaff/
code: https://github.com/123qwedsa123/CodeScaff
summary: "用智能体生成的操作程序辅助仿真强化学习，再蒸馏出能闭环纠错的双臂视觉策略。"
original: ../../sources/papers/codescaff_arxiv_2612_16912.md
sources:
  - ../../sources/papers/codescaff_arxiv_2612_16912.md
  - ../../sources/repos/codescaff.md
related:
  - ../methods/dagger.md
  - ../methods/behavior-cloning.md
  - ../methods/sim2real-transfer-workflow.md
authors:
  - "Jinhe Tang"
  - "Yuhao Wei"
  - "Ruixiao Dai"
  - "Yanan Zhou"
  - "Weiming Zhi"
---

# CodeScaff：从智能体编程到零样本移动双臂视觉策略 | CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies

> 署名核对（2027-01-02）：[arXiv:2612.16912v2 作者元数据](https://arxiv.org/abs/2612.16912v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

程序在仿真里演示任务怎么做，强化学习教师学会偏离后怎么继续，视觉学生再学闭环执行。真机部署不调用编码智能体，也不执行原程序。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GaP | Graph-as-Policy | 编排子目标与程序 |
| BC | Behavior Cloning | 从教师轨迹预测动作 |
| DAgger | Dataset Aggregation | 让教师标注学生实际访问的状态 |
| RL | Reinforcement Learning | 在仿真中训练教师 |

## 为什么重要

脚本能完成任务，不代表它能在抓握滑脱后恢复。CodeScaff 把生成成功示范与补齐纠错数据分开，程序只作为训练脚手架。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 悉尼大学（The University of Sydney） |

## 核心原理

1. GaP 可读取仿真精确物体位姿；保存覆盖不同布置的成功执行中间状态和短动作前缀。
2. FlashSAC 教师从这些状态探索，只在价值估计判断程序动作更优时模仿。可见物体用带噪位姿更新；短暂遮挡沿用历史估计，超时丢弃。
3. 重放教师轨迹、渲染机载视角，结合本体状态做[行为克隆](../methods/behavior-cloning.md)。再用 [DAgger](../methods/dagger.md) 从学生到过的状态和位姿记忆生成动作块纠错标签。

## 流程总览

```mermaid
flowchart LR
    A["实景重建与动作程序"] --> B["成功轨迹、中间状态与前缀"]
    B --> C["仿真教师：可见性约束和价值筛选"]
    C --> D["重放相机观测，训练视觉学生"]
    D --> E["从学生访问状态采集教师纠错"]
    E --> D
    D --> F["真机闭环：RGB 与机器人状态"]
```

## 源码运行时序图

据[固定提交的推物示例](../../sources/repos/codescaff.md)核对。示例在训练初态上的教师成功率不足 25% 时启用脚手架辅助回退，不能当作纯教师成绩。

```mermaid
sequenceDiagram
    autonumber
    participant R as run_end_to_end.py
    participant G as codescaff.gap
    participant L as FlashRFCLTrainer
    participant D as codescaff.distill
    R->>G: collect_scaffold_demos
    G-->>R: 示范与独立测试初态
    R->>L: train 并保存教师
    L-->>R: 训练结果
    R->>D: collect_teacher_visual_demos
    R->>D: train_visual_bc
    R->>D: run_dagger
    R->>D: evaluate_state_policy 与 evaluate_visual_policy
    D-->>R: 闭环评估结果
    R->>R: 写 summary.json
```

## 工程实践

论文用 MuJoCo 搭景、MuJoCo Warp 计算动力学、Isaac Sim 渲染标定视角。Apache-2.0 仓库附三自由度推物示例和机体接入模板，不含论文专用机型、标定或驱动。本次未执行示例、仿真或真机。

## 评测与结果

- 表 4：十项物理随机化仿真任务，原程序平均成功率 21.9%，状态教师 95.9%。
- 表 6：同类随机化设置下，视觉学生仅行为克隆为 60.7%，加入 DAgger 后为 84.2%。
- 图 9：移动双臂真机六项任务，每项每种方法各 30 次。在匹配初始位姿下，追加纠错数据的学生逐项优于仅行为克隆。无需部署后再训练，不等于无需实景重建和标定。

## 局限与风险

真机证据来自同一机体与预建任务，不支持外推到未知机器人和任意家庭任务。公开示例不复现真机数字。

## 对比与选型

直接执行 GaP 程序依赖精确物体位置且恢复有限。状态教师在仿真用状态和可见性记忆学习恢复；最终视觉学生用 RGB 和本体状态执行，不继承教师的状态输入。

## 结论

成功轨迹帮助教师探索；学生失败状态中的纠错轨迹才直接训练恢复能力，验收时分开记录。

- 验收脚本、状态教师和视觉学生时分开记录成功率。
- 固定独立初始状态，避免把训练端回退分支当作纯教师性能。
- 真机区分抓取失败、完成失败与纠错恢复。

## 关联页面

- [行为克隆](../methods/behavior-cloning.md) · [DAgger](../methods/dagger.md) · [仿真到真机迁移](../methods/sim2real-transfer-workflow.md)

- [纵深路线](../../roadmap/depth-imitation-learning.md)

## 参考来源

- [论文全文](../../sources/papers/codescaff_arxiv_2612_16912.md) · [源码核查](../../sources/repos/codescaff.md)

## 推荐继续阅读

- [作者项目主页](https://123qwedsa123.github.io/CodeScaff/)
