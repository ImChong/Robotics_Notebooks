---
type: entity
project_id: harness2-robotic
tags: [paper, manipulation, agentic, robot-agent-harness, sim2real]
status: complete
updated: 2026-12-10
arxiv: "2611.41846"
project: "https://galaxygeneralrobotics.github.io/Harness-2/"
summary: "Harness² 用外层编码智能体在仿真中为受限步骤训练或编写专用工具，再由内层 VLM 逐步调用视觉定位器、视觉运动技能和控制脚本。"
original: ../../sources/papers/harness2_robotic_arxiv_2611_41846.md
sources:
  - ../../sources/papers/harness2_robotic_arxiv_2611_41846.md
  - ../../sources/sites/harness2-robotic.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/visual-servoing.md
  - ../tasks/bimanual-manipulation.md
  - ./robodojo.md
  - ./paper-harness2.md
---

# Harness²：让 VLM 构建精细操作工具链 / Building Robotic Harnesses with a VLM Harness for Fine-Grained Manipulation

## 一句话定义

Harness² 用外层编码智能体在仿真中为受限步骤训练或编写专用工具，再由内层 VLM 逐步调用视觉定位器、视觉运动技能和控制脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本文中的含义 |
|---|---|---|
| VLM | Vision-Language Model | 负责阶段识别与工具调度 |
| VLA | Vision-Language-Action | 从仿真教师蒸馏的动作技能 |
| RGB | Red, Green, Blue | 部署感知使用普通彩色图像 |
| KPNet | Keypoint Network | 根据图像预测用于恢复位姿的关键点 |

## 为什么重要

编排正确不等于能插进钥匙孔。模型可能明白该做什么，却不具备所需的定位精度，或无法以接触过程所需频率闭环。该工作分别处理这两类限制，而不是让语言模型逐个输出电机动作。

## 核心机制

1. 外层智能体拆分任务，在仿真中用逐阶段的特权接管诊断来区分定位和控制瓶颈，选好工具并按失败反馈改版。
2. 需要控制技能时，在仿真用特权状态训练强化学习教师，以轨迹蒸馏视觉运动学生；需要精确感知时，从仿真渲染监督训练局部关键点定位器，并用已知物体几何恢复位姿。稳定的几何移动与视觉闭环也可以由脚本执行。
3. 内层 VLM 依据当前图像与工具卡选择、串联步骤。部署时模型冻结，主要用 RGB 与机器人本体信息，不在真机执行期间训练。

```mermaid
flowchart LR
  T["任务与仿真环境"] --> D["拆分阶段并做特权接管诊断"]
  D --> L["定位受限：训练关键点定位器"]
  D --> S["控制受限：训练教师并蒸馏动作技能"]
  D --> P["可直接实现：编写几何与闭环脚本"]
  L --> V["内层 VLM 调用工具"]
  S --> V
  P --> V
  V --> Q["仿真回合检查"]
  Q -->|失败| D
  Q -->|冻结后| R["真机独立评测"]
```

## 工程实践

用 [Robot Agent Harness](../methods/robot-agent-harness.md) 记下阶段、观察条件、工具与切换原因；对插入的几何末段，可参照[视觉伺服](../methods/visual-servoing.md)分开量对齐误差、接触重试和完整任务成功率。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与结果

| 场景 | Harness² | 对照与口径 |
|---|---:|---|
| RoboDojo 八项精细操作仿真 | 69.0% | 逐任务取当时榜单最佳条目后平均 38.5%，不是单一同配置策略 |
| 双 ARX X5：插充电器、插钥匙 | 各 9/10 | 同硬件 π0.5 用每项 100 次遥操作示范后训练，为 2/10、0/10 |
| 双 ARX X5：摆放鸡蛋 | 5/10 | 真机示范基线也是 5/10，不可称三项都领先 |

## 与相关工作对比

[谷歌 Harness²](./paper-harness2.md) 是同名不同工作，面向软件任务且优化运行文件，arXiv:2610.14224。这里的机器人 Harness² 可以训练低层工具权重。[RoboAgentLab](./paper-roboagentlab.md) 提供角色分类和运行记录，不是这个方法的实现。

## 结论

把精度和频率要求交给能测量或闭环执行的工具，高层 VLM 则负责编排。两项插入的收益是一组具体平台实验，并非通用成功率。

## 局限与风险

论文真机复刻仿真对象几何，使用相机标定，每项仅 10 次；无真机示范不等于无部署工程，也不能外推未知工件。项目页未见正式代码或权重，不提供臆测的源码时序。

## 关联页面

- [RoboDojo](./robodojo.md) · [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [来源归档 1](../../sources/papers/harness2_robotic_arxiv_2611_41846.md)
- [来源归档 2](../../sources/sites/harness2-robotic.md)

## 推荐继续阅读

- [官方项目的仿真与真机演示](https://galaxygeneralrobotics.github.io/Harness-2/)
