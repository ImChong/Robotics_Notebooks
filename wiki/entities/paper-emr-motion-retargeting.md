---
type: entity
project_id: emr-motion-retargeting
arxiv: "2612.03948"
project: https://rcl-robotics.github.io/emr-project/
code: https://github.com/Beat-in-our-hearts/EMR
status: complete
updated: 2026-12-05
tags: [paper, humanoid, dexterous-hand, motion-retargeting, seu, mbzuai]
summary: "用预计算几何代理和固定预算的约束筛选，在 CPU 上统一处理人形行走、灵巧手与全身人-物重定向。"
original:
  - ../../sources/papers/emr_motion_retargeting_arxiv_2612_03948.md
sources:
  - ../../sources/papers/emr_motion_retargeting_arxiv_2612_03948.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/loco-manipulation.md
  - ./paper-hrl-stack-03-omniretarget.md
---

# EMR：面向人形机器人与灵巧手的高效高保真动作重定向 | EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands

## 一句话定义

用预计算几何代理和固定预算的约束筛选，在 CPU 上统一处理人形行走、灵巧手与全身人-物重定向。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | Zuxing Lu、Jinyi Sun、Han Zhou、Changyin Sun、Xingxing Zuo；东南大学、穆罕默德·本·扎耶德人工智能大学 |
| 原文 | [arXiv 2612.03948v1](https://arxiv.org/abs/2612.03948v1) |
| 项目 | [官方项目页](https://rcl-robotics.github.io/emr-project/) |

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| HOI | Human–Object Interaction | 人和物体的交互 |
| QP | Quadratic Program | 二次优化子问题 |
| FPS | Frames per Second | 这里为重定向吞吐帧率 |

## 为什么重要

单看关节位置误差不足以衡量参考轨迹，地面穿透或手物接触漂移会使后续策略难以跟踪。

## 核心机制与流程

离线为地板、机器人身体与物体预计算几何代理；逐帧构造贴合、支撑和防穿透约束，仅保留最相关的固定数量候选。用线性化的运动学约束和松弛变量求解身体与手部关节；全身 HOI 将身体运动与双手接触按共有物体对齐。灵巧手与 HOI 需要手姿输入，纯身体动捕不能直接完成手物重定向。

```mermaid
flowchart LR
    A["人类动作与机器人物体模型"] --> B["离线计算接触和碰撞代理"]
    B["离线计算接触和碰撞代理"] --> C["在线筛选并线性化活跃约束"]
    C["在线筛选并线性化活跃约束"] --> D["迭代求解机器人运动学"]
    D["迭代求解机器人运动学"] --> E["导出轨迹和接触指标"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant I as scripts/retarget 的 locomotion、dexterous 或 hoi
    participant R as 任务加载配置与几何资产
    participant A as solvers 逐帧求解
    participant O as 任务保存轨迹文件
    I->>R: 加载输入与配置
    R-->>A: 生成结果
    A->>O: 传递产物
    Note over O: eval 单独统计接触和穿透
```

## 实验与评测

作者在六个数据集、G1/H2 和两种灵巧手上报告，单 CPU 线程较接触感知基线快 8–600 倍；论文的行走主表关闭自碰撞约束控制对照，而当前 CLI 默认启用，复现须对齐开关。下游闭环学习验证针对全身行走，不是灵巧抓取或全身 HOI 的真机成功率。

## 方法对比

EMR 在接触精度与速度上与接触感知基线比较。OmniRetarget 的交互网格与数据增广是另一条几何重定向路线，两者不能只以单项 FPS 排序。

## 工程实践

固定输入轨迹、机器人资产版本、CPU 线程数和自碰撞开关；分别量化接触、穿透及耗时，再用仿真确认策略训练可行。

## 局限与工程提示

纯运动学不约束平衡、摩擦锥或电机力矩；薄壁、快速动作仍可能出现短时穿透。v0.1.2 的额外机器人主要是行走配置，不等于论文展示或验证了这些机型的全部任务。

## 结论

几何代理加约束筛选适合大批量生成参考动作；动态可执行性要在下游闭环评测中验证。

## 关联页面

- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)
- [移动操作](../tasks/loco-manipulation.md)
- [OmniRetarget](./paper-hrl-stack-03-omniretarget.md)

## 参考来源

- [原文与官方资源归档](../../sources/papers/emr_motion_retargeting_arxiv_2612_03948.md)

## 推荐继续阅读

- [EMR 官方复现实验文档](https://github.com/Beat-in-our-hearts/EMR/tree/abb42e0dd692c166a2f455b3311d9ca1bd186269/docs/benchmarks)
