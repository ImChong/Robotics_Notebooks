---
type: entity
tags: [humanoid, diy, open-source, inmoov, 3d-printing, arduino]
status: complete
updated: 2026-11-02
related:
  - ./humanoid-robot.md
  - ../overview/robot-open-source-wechat-issue02-curator.md
  - ../tasks/manipulation.md
  - ../overview/open-source-buildable-humanoids-19-technology-map.md
sources:
  - ../../sources/sites/inmoov_official.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md
  - ../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md
summary: "InMoov：Gael Langevin 发起的开源 3D 打印真人比例人形，Arduino + MyRobotLab；官网与分步组装指南为主入口，模型文件常以云盘分发。"
original: ../../sources/sites/inmoov_official.md
---

# InMoov（开源 3D 打印人形）

## 一句话定义

**InMoov** 是 **Gael Langevin** 自 2012 年起维护的 **全球首个开源 3D 打印真人比例人形** 项目：以 **Arduino** 控制、**MyRobotLab** 等软件驱动；门户在 **[inmoov.fr](https://inmoov.fr/)**，组装路线在 **[build-yours](https://inmoov.fr/build-yours/)**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **极低成本 DIY 叙事**：文中给出 **约 800–1500 美元**量级（以当前 BOM 与汇率为准），适合 **创客与高校** 自建人形壳体研究 **感知–控制–外观** 耦合。
- **社区驱动分发**：模型与教程高度依赖 **社区镜像与云盘**，读者需核对 **版本与许可**。

## 开源入口（策展摘录）

| 类型 | 链接 |
|------|------|
| 官网 | [inmoov.fr](https://inmoov.fr/) |
| 组装指南 | [inmoov.fr/build-yours](https://inmoov.fr/build-yours/) |

> 转载文内 **谷歌云盘** 链接易失效；请以官网与社区论坛置顶资源为准。

## 机制与架构图

```mermaid
flowchart LR
    Portal["官网 (inmoov.fr) 与分步组装指南 (build-yours)"] --> Files["3D 模型文件与 BOM 物料清单"]
    Files --> Print["3D 打印真人比例人形壳体与机械件"]
    Print --> Ctrl["Arduino 控制器 + MyRobotLab 驱动"]
    Ctrl --> Platform["低成本开源人形平台 (感知–控制–外观耦合研究)"]
```

## 核心机制

InMoov：Gael Langevin 发起的开源 3D 打印真人比例人形，Arduino + MyRobotLab；官网与分步组装指南为主入口，模型文件常以云盘分发。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [人形机器人](./humanoid-robot.md)
- [Manipulation](../tasks/manipulation.md)
- [机器人开源宝库（微信策展第02期）索引](../overview/robot-open-source-wechat-issue02-curator.md)
- [Robot Software System Integration · 机器人软件系统集成](../methods/robot-software-integration.md)：该开源 3D 打印人形平台通过 Arduino 固件与 MyRobotLab 软件栈打通传感器与执行器控制集成。

## 推荐继续阅读

- [InMoov 官网 English 入口](https://inmoov.fr/)（语言切换以站点为准）

## 参考来源

- [inmoov_official](../../sources/sites/inmoov_official.md)
- [wechat_jixie_robot_open_source_treasury_issue02_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md)
