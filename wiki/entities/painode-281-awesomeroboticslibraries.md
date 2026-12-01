---
type: entity
title: "Awesome Robotics Libraries：机器人软件库与仿真工具选型目录"
project_id: awesome-robotics-libraries
tags: [curated-index, physical-ai, awesome-physical-ai, list, robotics-software, simulation]
status: complete
updated: 2026-12-01
code: https://github.com/jslee02/awesome-robotics-libraries
summary: "按软件职责分 16 类的机器人库与工具目录，涵盖中间件、模型、动力学、仿真、规划、控制、感知和学习；源数据可校验并生成 README，适合先筛候选再回原项目验证。"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/robot-software-integration.md
  - ../methods/robot-simulation-integration.md
  - ./pinocchio.md
  - ./mujoco.md
  - ../../roadmap/depth-robot-modeling-digital-twin.md
sources:
  - ../../sources/repos/pai_awesome_list_281_awesome-robotics-libraries.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/repos/pai_awesome_list_281_awesome-robotics-libraries.md
---

# Awesome Robotics Libraries：机器人软件库与仿真工具选型目录

*Awesome Robotics Libraries: A Curated Index of Robotics Software and Simulators*

## 一句话定义

[jslee02 的目录](https://github.com/jslee02/awesome-robotics-libraries)按软件职责整理机器人库、仿真器和工具，为选型提供候选入口，而不是一个能直接运行机器人的统一框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IK | Inverse Kinematics | 求满足目标位姿的关节配置 |
| MPC | Model Predictive Control | 滚动求解带约束的预测控制问题 |
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| URDF | Unified Robot Description Format | 描述连杆和关节结构的格式 |
| MJCF | MuJoCo XML File | MuJoCo 的机器人与场景建模格式 |

## 为什么重要

同一个“机器人仿真”需求可能是在找动力学函数、可嵌入的接触步进器、能加载场景的应用，或一套训练环境。按职责先选层，再比较具体版本，可以避免把这些工具当成同一类替代品。

## 核心原理

| 要找什么 | 分类与边界 |
|---|---|
| 接入软件和硬件 | 中间件与框架、硬件与驱动、模型描述。分别解决通信与进程组织、设备访问、模型数据。 |
| 运动计算与控制 | 运动学/动力学、运动规划/导航、控制、优化、数学/几何。运动学和逆动力学、无碰路径、滚动控制及通用数值求解有不同接口。 |
| 虚拟环境与训练 | 物理引擎、仿真器、机器人学习。关注是否需自己调用物理步进、是否需要场景传感器桥、是否需要任务与策略接口。 |
| 感知和开发数据 | SLAM/状态估计、感知、抓取/操作、数据/可视化。区分状态输入、位姿或抓取结果，以及记录与回放。 |
| 发现其他资料 | 相关 Awesome Lists；这是导航，不代表目录已核验它们的每个条目。 |

固定版本共有 16 类、228 条 YAML 记录。星标为 2026-10-12 快照；归档或到快照日已超过失活阈值的条目折叠保留。贡献指南将新条目准入与已有条目展示分开，读者不能从列表存在推断它满足当期新条目的所有门槛。

## 流程总览

```mermaid
flowchart LR
  req["明确待解决的接口或任务"] --> classif["按职责找到目录分类"]
  classif --> short["结合快照和对照文档圈定候选"]
  short --> upstream["回具体项目核对版本、授权和接口"]
  upstream --> bench["用同一模型和任务跑最小对照"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as 本地终端或 CI
  participant Valid as validate_entries.py
  participant Data as YAML 分类数据与日期文件
  participant Schema as entry.schema.json
  participant Gen as generate_readme.py
  participant Doc as README.md
  User->>Valid: 独立运行校验
  Valid->>Schema: 读取条目 schema
  Valid->>Data: 枚举分类并解析条目
  Valid-->>User: 返回通过或具体错误
  User->>Gen: 独立运行目录生成
  Gen->>Data: 读快照日期与分类条目
  Gen->>Gen: 拆分活动和折叠条目，按规则排序
  Gen->>Doc: 写出目录 Markdown
```

这是目录维护工具的真实运行链，不是被索引机器人的推理时序。固定提交实测 228 条通过校验、README 可一致再生成、10 项维护用例通过。

## 工程实践

- 若要四足或人形的逆动力学和雅可比，先看[Pinocchio](./pinocchio.md)等模型运算库；若要多接触时间推进，再检查[MuJoCo](./mujoco.md)等引擎的步进、接触求解和传感接口。
- [Isaac Lab](./isaac-lab.md)与[LeRobot](./lerobot.md)都在学习层，但任务环境、训练与真机数据工具的侧重点不同。按离线回放、仿真并行或真机数据接入选，不按星标一票决定。
- 做仿真候选对照时，固定同一机器人模型、步长、接触任务和 CPU/GPU 配置，记录稳定性、速度、模型导入差异和验证成本。优先以目标版本跑最小示例。

## 局限与风险

- 维护者的 COMPARISONS 文件是定期快照而非实时能力表；记录“可微”“GPU”时同时注明求解器或后端。星标、更新时间与兼容性、精度和实时性没有等价关系。
- 目录根许可 **CC0-1.0** 不覆盖其链接出去的工具、SDK 与资产，也不能用仓库可访问代替下游许可核验。
- 本次验证的是目录维护链；未逐个尝试 228 条资源，未重跑其中的性能基准。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：按中间件、驱动、规划与控制划分接口。
- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：把物理步进、场景和控制接入变成同一验证链。
- [机器人建模与数字孪生纵深 Stage 4](../../roadmap/depth-robot-modeling-digital-twin.md)：仿真分层和工具选型。
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)：查看原有策展关系。

## 参考来源

- [固定版本核读与可执行校验结果](../../sources/repos/pai_awesome_list_281_awesome-robotics-libraries.md)
- [Physical AI 并集目录](../../sources/repos/awesome-physical-ai-union-catalog.md)：历史索引，不替代一手仓库。

## 推荐继续阅读

- [上游物理引擎与动力学库对照](https://github.com/jslee02/awesome-robotics-libraries/blob/98c7b979a2bab7363a0444d1ecfecfbe45ba3c5a/COMPARISONS.md)
- [上游分类与贡献规则](https://github.com/jslee02/awesome-robotics-libraries/blob/98c7b979a2bab7363a0444d1ecfecfbe45ba3c5a/CONTRIBUTING.md)
