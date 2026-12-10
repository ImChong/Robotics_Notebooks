---
type: entity
title: Humanoid Everyday（开放世界人形操作数据集）
tags: [dataset, humanoid, manipulation, loco-manipulation, teleoperation, multimodal, usc, tri]
summary: "USC/TRI 大规模人形真机操作集：260 任务、10.3k 轨迹、300 万+ 帧多模态（RGB/深度/LiDAR/触觉+语言），含 loco-manipulation 与人–机交互，附云端标准化评测平台。"
updated: 2026-12-10
status: complete
arxiv: "2510.08807"
code: https://github.com/ausbxuse/Humanoid-Everyday
project: https://humanoideveryday.github.io/
related:
  - ../tasks/loco-manipulation.md
  - ../tasks/teleoperation.md
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ../concepts/embodied-data-cleaning.md
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
sources:
  - ../../sources/sites/humanoideveryday.md
  - ../../sources/repos/humanoid-everyday.md
  - ../../sources/papers/loco_manip_161_survey_069_humanoid.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
original:
  - ../../sources/sites/humanoideveryday.md
  - ../../sources/repos/humanoid-everyday.md
---

# Humanoid Everyday

## 一句话定义

**Humanoid Everyday**（Zhao et al., arXiv:[2510.08807](https://arxiv.org/abs/2510.08807)，2025）是 USC 与 Toyota Research Institute 发布的 **大规模人形机器人开放世界操作数据集**：通过高效 **人监督遥操** 采集真机多模态轨迹，覆盖从灵巧操作到 **下肢 loco-manipulation** 与 **人–机交互**，并提供 **云端评测平台** 供策略标准化部署与反馈。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TRI | Toyota Research Institute | 丰田研究院，本数据集合作方之一 |
| RGB-D | RGB + Depth | 彩色与深度多模态传感 |
| LiDAR | Light Detection and Ranging | 激光雷达，场景几何感知 |
| VLA | Vision-Language-Action | 视觉–语言–动作端到端策略范式 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Loco-Manipulation | Locomotion + Manipulation | 移动中同时完成操作的任务形态 |

## 为什么重要

- **真机人形数据而非人体 MoCap**：与 [AMASS](./amass.md)、[OMOMO](./omomo-dataset.md) 等 **人类参考运动** 不同，本集直接记录 **人形机器人执行** 的轨迹，省去重定向环节即可研究 manipulation / loco-manipulation 学习。
- **任务与传感广度**：**260 任务 / 7 大类**（含可变形物体、关节物体、工具使用、高精度操作等），**RGB + 深度 + LiDAR + 触觉 + 语言**，弥补既有集偏固定台架或缺下肢运动的问题。
- **评测基础设施**：除开源数据外提供 **cloud evaluation**，降低「各实验室环境不一致导致不可比」的摩擦。

## 核心信息

| 字段 | 内容 |
|------|------|
| 轨迹 | **10.3k** 条 |
| 帧数 | **3M+** @ **30 Hz** |
| 任务 | **260** 项 · **7** 大类 |
| 大类示例 | Loco-Manipulation、可变形/关节物体、工具使用、高精度操作、人–机交互等 |
| 项目页 | <https://humanoideveryday.github.io/> |
| 论文 | <https://arxiv.org/abs/2510.08807> |

## 流程总览（数据与评测）

```mermaid
flowchart LR
  tele[人监督遥操采集]
  data[多模态轨迹<br/>RGB / 深度 / LiDAR / 触觉 / 语言]
  train[策略学习<br/>论文内代表性方法分析]
  cloud[云端评测平台]
  tele --> data --> train
  train --> cloud
```

## 工程实践

- **多模态对齐使用**：数据集以 30 Hz 同步记录 RGB、深度、LiDAR、触觉与语言指令，训练端到端 VLA 或 loco-manipulation 策略时可直接按任务子集（260 任务 / 7 大类）切分。
- **云端标准化评测**：复现或对比策略时优先接入官方 cloud evaluation 平台，避免各实验室硬件与场景差异导致的不可比问题。
- **官方数据加载与转换**：`ausbxuse/Humanoid-Everyday` 提供 `Dataloader` 按 episode/帧懒加载压缩深度（LZMA）与 PCD 点云，另附 `scripts/he2lerobot.py` 将本地解压轨迹转换为 LeRobot 格式（或直接从 Hugging Face `USC-GVL/humanoid-everyday` 拉取约 1 TB 完整集及 H1/G1 轻量状态–动作子集）。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户脚本 / 转换任务
  participant DL as humanoid_everyday.Dataloader
  participant FS as 任务目录 / data.json
  participant Conv as scripts/he2lerobot.py
  User->>DL: Dataloader(task_zip_path)
  DL->>FS: 解压 zip 并遍历检索 data.json 索引 episodes_index
  User->>DL: 读取 episode[idx] 切片
  DL->>FS: _load_frame 同步解码 PNG RGB、LZMA 深度与 PCD 点云
  DL-->>User: 返回含 states / actions / image / depth / lidar 的字典
  User->>Conv: 运行 HE2LeRobotConverter 转换本地目录
  Conv->>FS: 校验 robot_type(h1/g1) 与关节/力矩序列并打包输出
```

> 核对依据（2026-12-10）：[`ausbxuse/Humanoid-Everyday@7c427fdb`](https://github.com/ausbxuse/Humanoid-Everyday/tree/7c427fdb01a919dfd1b0697353e41b689a0f7e26) · [`humanoid_everyday/core.py`](https://github.com/ausbxuse/Humanoid-Everyday/blob/7c427fdb01a919dfd1b0697353e41b689a0f7e26/humanoid_everyday/core.py)、[`scripts/he2lerobot.py`](https://github.com/ausbxuse/Humanoid-Everyday/blob/7c427fdb01a919dfd1b0697353e41b689a0f7e26/scripts/he2lerobot.py)、[`USC-GVL/Humanoid-Teleop@28d38d6c`](https://github.com/USC-GVL/Humanoid-Teleop/tree/28d38d6cd3be8995e7e91f34ababa99234f49d5a)。

## 常见误区或局限

- **不是运动参考库**：不宜与 AMASS / PHUMA 等 **tracking 参考轨迹** 混用；定位是 **端到端操作/ loco-manipulation 学习数据**。
- **与 Paper Notebooks 深读分工**：姊妹仓库深读笔记尚未完成时，本页提供 **跨主题知识库级** 数据集归纳；细粒度实验表以论文与项目页为准。
- **泛化边界**：开放世界任务广，但采集平台与机器人形态仍决定 sim2real 与跨机型迁移上限。

## 与其他页面的关系

- **论文索引占位**：[Humanoid Everyday（Paper Notebooks）](./humanoid-everyday-dataset.md)
- **任务域**：[Loco-Manipulation](../tasks/loco-manipulation.md)、[Teleoperation](../tasks/teleoperation.md)
- **选型对照**：[humanoid-reference-motion-datasets](../comparisons/humanoid-reference-motion-datasets.md)、[HIW-500](./hiw-500-dataset.md)（家庭 in-the-wild 遥操作 · 500+ h）

## 参考来源

- [Humanoid Everyday 项目页归档](../../sources/sites/humanoideveryday.md)
- [Humanoid Everyday 源码归档](../../sources/repos/humanoid-everyday.md)
- [人形 Loco-Manip 161 篇 #069 策展摘录](../../sources/papers/loco_manip_161_survey_069_humanoid.md)
- [人形 Loco-Manip 161 篇总表](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- 项目页：<https://humanoideveryday.github.io/>
- 论文：<https://arxiv.org/abs/2510.08807>

## 关联页面

- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Teleoperation](../tasks/teleoperation.md)
- [AMASS](./amass.md) — 人体 MoCap 参考库对照
- [PHUMA](./dataset-bfm-phuma.md) — 预重定向 G1 locomotion 对照
- [人形 Loco-Manip 161 篇 · 03 视觉感知驱动](../overview/loco-manip-161-category-03-visuomotor.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Humanoid Everyday](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Humanoid_Everyday__A_Comprehensive_Robotic_Dataset_for_Open-World_Humanoid_Manipulation/Humanoid_Everyday__A_Comprehensive_Robotic_Dataset_for_Open-World_Humanoid_Manipulation.html)
- [机器人论文阅读笔记：Humanoid Everyday](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/Humanoid_Everyday__Comprehensive_Robotic_Dataset_for_Open-World_Humanoid_Manipulation/Humanoid_Everyday__Comprehensive_Robotic_Dataset_for_Open-World_Humanoid_Manipulation.html)
- [Humanoid Everyday 项目页](https://humanoideveryday.github.io/) — 任务分布、技术摘要视频与云端评测入口
- [RoboCasa 大规模日常任务仿真](https://arxiv.org/abs/2406.02545) — 仿真侧日常操作基准对照
