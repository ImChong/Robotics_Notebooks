---
type: entity
tags: [paper, sjtu, shanghai-innovation-institute, noematrix]
status: complete
updated: 2026-12-07
arxiv: "2612.00146"
venue: arXiv
project_id: arise
project: https://seeple.github.io/arise/
original:
  - ../../sources/papers/arise_arxiv_2612_00146.md
sources:
  - ../../sources/papers/arise_arxiv_2612_00146.md
  - ../../sources/sites/arise.md
summary: "在执行前把动作块画成对齐到实物的末端轨迹，让操作者只修改还没执行且有问题的路点，留住原策略提出的有用动作。"
---

# ARISE：在 AR 中预览、局部改写策略动作 / Augmented-Reality Intervention with Action Preview and Spatial Editing for Robot Policy Adaptation

## 一句话定义

在执行前把动作块画成对齐到实物的末端轨迹，让操作者只修改还没执行且有问题的路点，留住原策略提出的有用动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| AR | Augmented Reality | 在真机旁叠加空间对齐的轨迹预览 |
| HITL | Human in the Loop | 操作员在策略访问状态中收集纠正 |
| FT | Fine-Tuning | 用已执行的纠正窗口微调策略 |
| HG-DAgger | Human-Gated Dataset Aggregation | 通过人工接管采集纠正的对照 |

## 为什么重要

若要等错误发生后再用遥操作接管，操作员可能既要恢复场景又要重新生成一整段动作。将动作块提前显示，可以在未碰到工件前改动错误点，并为同一观测保存原计划及其局部改正版。

| 项目 | 内容 |
| --- | --- |
| 机构 | 上海交通大学、上海创智学院、诺玛矩阵 |
| 论文 | Augmented-Reality Intervention with Action Preview and Spatial Editing for Robot Policy Adaptation |

## 核心机制

用机器人工作站把当前动作块转换成末端笛卡尔位姿和夹爪状态，并将它注册到头显参考系。触发暂停后冻结执行与推理；操作者选未来路点、调整位置/姿态或夹爪目标，位姿变化按邻近路点衰减；恢复时执行编辑后的剩余段。微调用连续掩膜，只监督纠正窗口的已执行目标；残差路线冻结基础策略，按实际执行边界将原计划与编辑后缀左对齐，学习平移、旋转及夹爪增量。

## 流程总览

```mermaid
flowchart LR
  M0["策略生成当前动作块"]
  M1["头显预览尚未执行的末端路点"]
  M2["人工暂停并局部编辑"]
  M3["执行改后轨迹并记录原始与修改计划"]
  M4["微调策略或训练冻结基座之上的残差"]
  M0 --> M1 --> M2 --> M3 --> M4
```

## 工程实践

实体平台是 Flexiv Rizon 4s、腕部鱼眼相机及 Meta Quest 3（Unity 2022.3），论文附录区分头显 60 Hz 控制数据和 25 Hz 腕部图像。每轮先保留原计划和执行锚点，再录下实际跑过的纠正段和掩膜；不要把暂停、撤回或计划中未执行的动作当训练真值。

| 项目 | 核查结果 |
| --- | --- |
| 源码运行时序图 | **不适用**：未核实可运行的官方项目源码。上述流程是论文方法，不代表复现通过。 |

## 评测与对比

布置餐桌、线缆走线、挂中国结三项真机任务，单轮每方法采集预算依次 30/30/20 回合，评估分别 60/60/40 次。两轮后微调分别 56/60、57/60、35/40；残差 52/60、55/60、31/40。按任务等权平均，基础策略 10.6%，微调 91.9%，残差 85.3%；等权平均不同于把三项分母直接合并。与出错后再通过遥操作接管（如 HG-DAgger 对照）相比，ARISE 将介入提前至动作执行前并仅覆盖局部路点窗口。

## 结论

在执行前把动作块画成对齐到实物的末端轨迹，让操作者只修改还没执行且有问题的路点，留住原策略提出的有用动作。

- 让介入发生在错误执行前，保留可复用的正确动作段。
- 记录原动作和编辑后序列，按执行边界而非原动作块起点对齐残差。
- 若错误类型随迭代增多，分别检验紧凑残差容量和全量微调收益。

## 局限与风险

依赖正确的手眼/头显空间注册及操作者判断；没有把预览或手动暂停当作独立验证的安全保障。只验证了三项台面操作；本页关联移动操作是面向人工纠正接口的参考，不表示论文验证了移动底盘。官方页有演示与论文，未见可运行实现或策略权重。

## 关联页面

- [视觉语言动作模型](../methods/vla.md)：对照动作块接口；论文实验基座是 Diffusion Policy。
- [移动操作](../tasks/loco-manipulation.md)：在更复杂任务中参考如何分开验收计划预览与动作执行。

## 参考来源

- [原文及通读记录](../../sources/papers/arise_arxiv_2612_00146.md)
- [官方项目归档](../../sources/sites/arise.md)

## 推荐继续阅读

- [ARISE 官方项目](https://seeple.github.io/arise/)
