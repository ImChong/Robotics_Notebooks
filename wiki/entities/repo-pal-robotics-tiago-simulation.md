---
type: entity
status: complete
project_id: repo-pal-robotics-tiago-simulation
updated: '2026-12-10'
tags:
- repo
- github
summary: pal-robotics/tiago_simulation 的独立仓库级详情；本站归类为机器人仿真，记录其上游入口、可见文档及验证边界。
code: https://github.com/pal-robotics/tiago_simulation
repository_owner: pal-robotics
original:
- ../../sources/repos/repo-pal-robotics-tiago-simulation.md
sources:
- ../../sources/repos/repo-pal-robotics-tiago-simulation.md
related:
- ../methods/robot-simulation-integration.md
- ../methods/engineering-simulation-workflow.md
---

# tiago_simulation 仓库详情 | pal-robotics/tiago_simulation

## 一句话定义

`pal-robotics/tiago_simulation` 是本索引列入机器人仿真的仓库；细分功能以作者文档为准。

这是 PAL Robotics 为 TIAGo 提供的 ROS 2 仿真启动仓；README 的先决条件指向 ROS 2 Humble，不是实机驱动包。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| README | Read Me | 维护者给出的仓库用途与入口说明 |

## 为什么重要

按仓库身份归档，区分 `pal-robotics/tiago_simulation` 的资料、依赖和发布范围与同主题的论文或分支。 上游将默认分支标为 `humble-devel`。

## 核心机制与资料入口

这是 PAL Robotics 的 TIAGo ROS 2 Humble 仿真启动仓，模型、控制和示例依赖其他包，不是单仓可直接运行的仿真器。启动文件启用模拟时钟、构造资源路径并包含 Gazebo world，随后声明生成机器人与 bringup；导航和 MoveIt 分别由开关启用，公开导航路径才传入相应公开仿真配置。README 推荐 Cyclone DDS 是其环境观察而非所有部署硬性要求。启动图描述 include 和条件，不保证节点就绪顺序；未启动 Gazebo。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as ROS 2 launch
    participant Main as TIAGo 主启动文件
    participant Sim as Gazebo 与机器人启动
    participant Apps as 导航或 MoveIt
    CLI->>Main: 传入机器人与场景配置
    Main->>Main: 启用模拟时钟并检查公开仿真
    Main->>Sim: 包含 world、生成与 bringup
    opt 显式启用导航或规划
        Main->>Apps: 包含对应的启动描述
    end
```

## 工程实践

先记录引擎版本、物理步长、场景资产和控制接口，再讨论速度或迁移。

## 局限

本页基于固定版本的上游资料；文档核对不是运行验证。未安装依赖、下载权重或做仿真、硬件验证；未核对许可条款时也不据此判断可商用。

## 关联页面

- [robot-simulation-integration](../methods/robot-simulation-integration.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/pal-robotics/tiago_simulation)
- [核对的 README](https://github.com/pal-robotics/tiago_simulation/blob/43cb13f383216c4a36210374ebffe220f6c9469d/README.md)
- [档案与版本信息](../../sources/repos/repo-pal-robotics-tiago-simulation.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
