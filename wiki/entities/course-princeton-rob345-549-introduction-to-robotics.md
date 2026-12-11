---
type: entity
project_id: princeton-rob345-549-introduction-to-robotics
tags: [course, princeton, robotics, imitation-learning]
status: complete
updated: 2026-12-11
project: https://irom-lab.princeton.edu/intro-to-robotics/
code: https://github.com/Princeton-Introduction-to-Robotics/F2026
original:
  - ../../sources/courses/princeton-rob345-549-introduction-to-robotics.md
sources:
  - ../../sources/courses/princeton-rob345-549-introduction-to-robotics.md
  - ../../sources/repos/princeton-rob345-549-introduction-to-robotics.md
related:
  - ../methods/behavior-cloning.md
  - ../methods/robot-navigation-workflow.md
summary: "普林斯顿 ROB 345/549 从路径规划、反馈控制和定位建图讲到模仿学习，并用 Crazyflie 项目把这些环节串起来。"
---

# 普林斯顿机器人导论（ROB 345 / 549） / Introduction to Robotics

## 一句话定义

普林斯顿大学 Anirudha Majumdar 主讲的机器人导论，以规划、控制、感知到学习的顺序组织讲授和实践。

## 英文缩写速查

| 缩写 | 英文全称 | 课程里的用途 |
|---|---|---|
| RRT | Rapidly-exploring Random Tree | 几何空间中的采样规划 |
| LQR | Linear Quadratic Regulator | 在线性模型和二次代价下设计反馈控制 |
| SLAM | Simultaneous Localization and Mapping | 同时估计机器人位姿和环境地图 |
| BC | Behavior Cloning | 用示范观测和动作训练策略 |
| DAgger | Dataset Aggregation | 让专家标注学习策略实际遇到的状态 |

## 为什么重要

课程把机器人基础算法和示范学习放在同一条学习路径上。ROB 345 面向本科高年级，ROB 549 面向博士一年级。先备知识包括多元微积分、线性代数、基础概率与微分方程，以及 Python 编程。公开课页由普林斯顿 IRoM Lab 提供，正式选课使用校内 Canvas。

## 核心机制

| 建议选读 | 看什么 |
|---|---|
| 第 2–6 讲：规划 | 图搜索与 RRT，再到动力学、微分平坦性和轨迹优化 |
| 第 7–8 讲：控制 | 稳定性、PD 与 LQR，串起规划与反馈执行 |
| 第 9–15 讲：定位和建图 | 光流、贝叶斯滤波、卡尔曼与粒子滤波，接到栅格、视觉及 VGGT 的 SLAM |
| 第 16–22 讲：学习 | 模仿学习、流匹配行为克隆、VLA、数据增强与 DAgger；随后介绍 RL、世界模型和机器人智能体 |

公开课程目录还列有第 23 讲的就业、伦理和法律主题，但该行未提供视频或讲义链接。

```mermaid
flowchart TD
  A["几何规划与轨迹优化"] --> B["反馈控制"]
  B --> C["状态估计和建图"]
  C --> D["仿真作业：比较两类行为克隆"]
  D --> E["期末项目：视觉示范到闭环评估"]
```

## 工程实践

- **Lab 2** 是有 TODO 的 RRT 教学作业，包含硬件实验；**Lab 8** 则在二维模拟环境比较流匹配与回归式行为克隆，不依赖真机飞行。源码的部分练习留给学生完成，不能当作已验证的开箱即用策略。
- **期末项目** 和 Lab 8 不同：期末使用 Crazyflie 摄像机示范，课程提供录制、检查和数据装载代码，模型由学生自行设计。README 给出教师团队采集的 38 条示范的单独下载入口，数据不在 Git 仓库。
- 自学优先读讲义、做离线或仿真部分。项目数据按整个回合拆分而不是随机拆视频帧；把裁剪位置、分辨率、归一化统计和动作词表与检查点一起保存。

## 源码运行时序图

固定 [F2026 提交 `285cee575`](https://github.com/Princeton-Introduction-to-Robotics/F2026/tree/285cee57535aa8cedfc8966e4f39ffcd5e5dd529)。时序来自期末项目 [README](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/FinalProject/README.md) 和 [数据加载与预处理代码](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/FinalProject/dataloader.py)，描述数据与模型接口，不代表本次运行了课程或真机。

```mermaid
sequenceDiagram
  participant C as 课程示范日志
  participant D as create_dataloaders
  participant M as 学生模型
  participant I as preprocess_frame
  C->>D: 读取每回合图像、状态和动作
  D->>D: 按回合划分训练和验证
  D-->>M: 返回样本批次与训练统计
  M->>M: 训练并保存权重和预处理配置
  I-->>M: 用一致裁剪和变换生成推理张量
```

## 局限与风险

公开材料与正式课堂支持不是同一回事。课程作业需完成留空代码；硬件部分应在课方规定环境内完成。仅静态核对了公开大纲和代表性作业、期末项目入口，未观看整套课程、下载示范数据、训练或运行硬件。仓库 MIT 不自动覆盖站外视频、讲义及示范数据。

## 关联页面

- [行为克隆](../methods/behavior-cloning.md)：理解从示范训练策略，以及训练分布与闭环执行的差异。
- [机器人导航工作流](../methods/robot-navigation-workflow.md)：对照定位、规划、控制之间的接口。

## 参考来源

- [课程一手资料归档](../../sources/courses/princeton-rob345-549-introduction-to-robotics.md)
- [固定版作业与期末项目源码归档](../../sources/repos/princeton-rob345-549-introduction-to-robotics.md)

## 推荐继续阅读

- [Princeton IRoM Lab 公开课程页](https://irom-lab.princeton.edu/intro-to-robotics/)
- [Lab 8：流匹配行为克隆](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/Lab8.ipynb) · [期末项目 README](https://github.com/Princeton-Introduction-to-Robotics/F2026/blob/285cee57535aa8cedfc8966e4f39ffcd5e5dd529/FinalProject/README.md)
