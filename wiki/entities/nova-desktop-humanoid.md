---
type: entity
project_id: nova-desktop-humanoid
tags:
  - humanoid
  - desktop-robot
  - 3d-printing
  - companion
  - ai-interaction
status: complete
updated: 2026-11-02
related:
  - ../entities/humanoid-robot.md
  - ../entities/open-source-humanoid-hardware.md
  - ../overview/open-source-buildable-humanoids-19-technology-map.md
sources:
  - ../../sources/repos/nova_desktop_humanoid.md
  - ../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md
summary: "Nova Desktop Humanoid 在文中被描述为 Hayden Woodger（United Robotics）开发的桌面陪伴型人形：3D 打印结构、少量 ST3215 舵机，支持人脸追踪、语音对话、表情动画与记忆（文章说法）。"
original: ../../sources/repos/nova_desktop_humanoid.md
---

# Nova Desktop Humanoid

**Nova Desktop Humanoid**（[官网/页面](https://www.novarobot.co.uk/)）是 [GitHubStore《19 款能自己造的开源人形机器人》](https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg) 的第 7 项，文章标价 约 $150。

## 一句话定义

**Nova Desktop Humanoid 在文中被描述为 Hayden Woodger（United Robotics）开发的桌面陪伴型人形：3D 打印结构、少量 ST3215 舵机，支持人脸追踪、语音对话、表情动画与记忆（文章说法）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ST3215 | ST3215 serial bus servo | 文章提到的舵机型号 |

## 为什么重要

- 属于文章按成本从低到高排列的「能自己造」清单；横向对比见 [能自己造的开源人形机器人 19 款：按成本与形态排序的阅读坐标](../overview/open-source-buildable-humanoids-19-technology-map.md)。
- 价格为文章标价（约 $150），入库日未核实。

## 核心信息

| 项 | 内容 |
|----|------|
| **链接** | [官网/页面](https://www.novarobot.co.uk/) |
| **许可（核查）** | 未核实 |
| **最近提交** | 未核实 |

## 文章说法核对

- **文章：** 文章称设计文件可在 Printables、Creality Cloud 获取，官网 novarobot.co.uk。
- **README / 核查：** 文章未给 GitHub 仓库；本次未访问官网或 Printables / Creality Cloud，**无法核对任何细节**。
- **差异与保留：** 本节点只有文章表述，价格、功能与「开源」程度均未核实；STL 是否带开源许可不明。

## 机制与架构图

```mermaid
flowchart LR
    Files["据文章描述的设计来源 (Printables / Creality Cloud / novarobot.co.uk)"] --> HW["桌面陪伴硬件 (3D 打印结构 + 少量 ST3215 舵机)"]
    HW --> Func["交互能力 (人脸追踪 / 语音对话 / 表情动画 / 记忆)"]
```

## 核心机制

Nova Desktop Humanoid 在文中被描述为 Hayden Woodger（United Robotics）开发的桌面陪伴型人形：3D 打印结构、少量 ST3215 舵机，支持人脸追踪、语音对话、表情动画与记忆（文章说法）。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [humanoid-robot](../entities/humanoid-robot.md)
- [open-source-humanoid-hardware](../entities/open-source-humanoid-hardware.md)
- [open-source-buildable-humanoids-19-technology-map](../overview/open-source-buildable-humanoids-19-technology-map.md)
- [人形机器人智能语音交互](../methods/humanoid-voice-interaction.md)：参考人形机器人智能语音交互流程，了解桌面陪伴机器人实现语音对话与交互闭环的典型链路。
- [Parametric CAD Workflow · 参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：对照参数化 CAD 建模流程，理解 3D 打印桌面级人形结构件的设计迭代与舵机装配约束。

## 参考来源

- [nova_desktop_humanoid.md](../../sources/repos/nova_desktop_humanoid.md)
- [wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md](../../sources/blogs/wechat_githubstore_19_buildable_open_source_humanoids_2026-11-02.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/UUwUAcKdVrlo-N60Oar3Xg)

## 推荐继续阅读

- [humanoid-robot](../entities/humanoid-robot.md)
- [open-source-humanoid-hardware](../entities/open-source-humanoid-hardware.md)
