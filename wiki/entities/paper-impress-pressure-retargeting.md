---
type: entity
project_id: impress-pressure-retargeting
arxiv: "2612.22931"
project: https://vr-impress.github.io/
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/impress-pressure-retargeting-arxiv-2612-22931.md
sources:
  - ../../sources/papers/impress-pressure-retargeting-arxiv-2612-22931.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/bimanual-manipulation.md
summary: "压力描述接触的位置、强弱与时序；重定向把接触条件和物体行为一起比较，不只复制手部几何。压力由仿真接触生成，不代表实机佩戴压力传感器。"
---

# 用接触压力重定向 VR 示范 | ImPress: Imitation Learning from VR Human Demonstrations via Contact Pressure-Guided Retargeting

## 一句话定义

压力描述接触的位置、强弱与时序；重定向把接触条件和物体行为一起比较，不只复制手部几何。

## 英文缩写速查

- **VR**（Virtual Reality）：虚拟现实示范。

## 为什么重要

交接与插入尤其依赖接触阶段；仅匹配人手姿态经常会丢失物体实际发生的变化。

## 核心机制

压力描述接触的位置、强弱与时序；重定向把接触条件和物体行为一起比较，不只复制手部几何。压力由仿真接触生成，不代表实机佩戴压力传感器。

```mermaid
flowchart LR
    A["VR 操作数字物体"] --> B
    B["仿真记录压力与对象状态"] --> C
    C["按机器人接触结构搜索动作"] --> D
    D["模仿训练与接触奖励微调"]
```

## 实验与评测

表 2：8 项任务、3 种末端，每任务 100 条示范，复现任务结果 72.4%，SPIDER+CG 为 32.0%。表 3 的仿真策略泛化另算，接触微调为 55.7%，行为克隆 32.9%。数据集 71 项共 7,100 条。

## 与其他工作对比

几何靠近不意味着抓稳或插入，物体最终状态才是重定向成功标签。仿真压力与受扰动的策略评估都不能作为实机成功率。

## 工程实践

同一段示范可分别给三种末端，按物体状态而非关节轨迹差异比较。

## 局限

压力记录取自仿真，真实接触误差仍待独立验证。

## 结论

压力描述接触的位置、强弱与时序；重定向把接触条件和物体行为一起比较，不只复制手部几何。

## 推荐继续阅读

复查表 1–3、附录表 7–12。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [方法入口](../methods/robot-motion-retargeting-workflow.md)
- [应用与验证](../tasks/bimanual-manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22931v1) · [作者项目页](https://vr-impress.github.io/)
- [核查归档](../../sources/papers/impress-pressure-retargeting-arxiv-2612-22931.md)
