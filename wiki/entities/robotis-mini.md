---
type: entity
project_id: robotis-mini
tags:
  - humanoid
  - dynamixel
  - kit
  - robotis
  - education
status: complete
updated: 2026-11-02
code: https://github.com/ROBOTIS-GIT/emanual
related:
  - ../entities/humanoid-robot.md
  - ../entities/open-source-humanoid-hardware.md
  - ../overview/open-source-buildable-humanoids-19-technology-map.md
sources:
  - ../../sources/repos/robotis_mini.md
  - ../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md
summary: "ROBOTIS MINI 在文中被描述为基于 DYNAMIXEL XL-320 的紧凑人形套件，官方设计文件（STL/STP）与文档位于 ROBOTIS-GIT/emanual 的 mini 页面。"
original:
  - ../../sources/sites/last500-20261212-rank-707.md
---

# ROBOTIS MINI

**ROBOTIS MINI**（[GitHub](https://github.com/ROBOTIS-GIT/emanual)，[相关链接](https://github.com/japonophile/darwin)）是 [GitHubStore《19 款能自己造的开源人形机器人》](https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg) 的第 14 项，文章标价 约 $540。

## 一句话定义

**ROBOTIS MINI 在文中被描述为基于 DYNAMIXEL XL-320 的紧凑人形套件，官方设计文件（STL/STP）与文档位于 ROBOTIS-GIT/emanual 的 mini 页面。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| XL-320 | DYNAMIXEL XL-320 | ROBOTIS 小型舵机 |
| STP | STEP file | CAD 交换格式 |

## 为什么重要

- 属于文章按成本从低到高排列的「能自己造」清单；横向对比见 [能自己造的开源人形机器人 19 款：按成本与形态排序的阅读坐标](../overview/open-source-buildable-humanoids-19-technology-map.md)。
- 价格为文章标价（约 $540），入库日未核实。

## 核心信息

| 项 | 内容 |
|----|------|
| **链接** | [GitHub](https://github.com/ROBOTIS-GIT/emanual)，[相关链接](https://github.com/japonophile/darwin) |
| **许可（核查）** | 未核实 |
| **最近提交** | 未核实 |

## 文章说法核对

- **文章：** 文章称提供设计文件、编程工具与详细文档，社区有 ROS 等二次开发，社区示例为 japonophile/darwin。
- **README / 核查：** ROBOTIS-GIT/emanual 与 japonophile/darwin 经 git ls-remote 均可达；darwin 仓库 README 为「Darwin Mini」的 CoppeliaSim（V-REP）场景搭建说明，MIT 许可，最近提交 2020-06-20。emanual 为大型文档仓库，本次未克隆、未核对 mini 页面内容。
- **差异与保留：** 官方设计文件的开放范围与许可未核实；darwin 仓库是 Darwin Mini 仿真示例，是否等同于 ROBOTIS MINI 的社区示例以文章为准。

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    E["官方设计文件与文档 (ROBOTIS-GIT/emanual mini, STL/STP)"] --> H["ROBOTIS MINI 硬件套件 (DYNAMIXEL XL-320 舵机)"]
    H --> P["编程工具与 ROS 二次开发"]
    E --> S["社区仿真示例 (japonophile/darwin CoppeliaSim)"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：`ROBOTIS-GIT/emanual` 为官方文档与 CAD 资产托管库，社区引用示例仅作演示对照，本硬件套件无独立的单一可执行策略训练主仓。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [humanoid-robot](../entities/humanoid-robot.md)
- [open-source-humanoid-hardware](../entities/open-source-humanoid-hardware.md)
- [open-source-buildable-humanoids-19-technology-map](../overview/open-source-buildable-humanoids-19-technology-map.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：ROBOTIS MINI 作为基于 DYNAMIXEL XL-320 的紧凑型人形硬件套件，可用于入门级双足步行与全身姿态控制实践。
- [Robot Model Description and Asset Integration · 机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：官方提供 STL 与 STP 结构设计文件，社区亦围绕其开展了仿真场景搭建与机器人模型接入。

## 参考来源

- [robotis_mini.md](../../sources/repos/robotis_mini.md)
- [wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md](../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg)

## 推荐继续阅读

- <https://github.com/ROBOTIS-GIT/emanual>
- <https://github.com/japonophile/darwin>
- <https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg>


## 一手证据核对：官方 e-manual 完整手册、装配与动作控制

ROBOTIS MINI 的 R+ Task 与 R+ Motion 用途分列；普通停止按钮在进行中会等当前动作单元结束。

软件按钮不是瞬时安全隔离，工程验收要与厂方安全距离和装配注意事项分开。

- [原文核对归档](../../sources/sites/last500-20261212-rank-707.md)。
