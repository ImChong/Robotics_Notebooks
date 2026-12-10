---
type: entity
tags: [consumer-electronics, camera, data-collection, dyson]
status: complete
updated: 2026-11-15
summary: "Dyson CameraJet（2026-09）：带 100k 像素口腔相机与 Gap Optical Targeting AI 的电动牙刷；官方称图像不存云；机器人圈解读为潜在臂部运动数据采集形态。"
related:
  - ../queries/humanoid-robot-data-collection-landscape.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
original: ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Dyson CameraJet

**Dyson CameraJet™**（2026-09 发布，约 **$499**）是带 **100k 像素宏距口腔相机** 与 **Gap Optical Targeting™** 机器学习算法的电动牙刷：以约 **28 fps** 识别齿缝并 **100 ms 内** 喷射漱口水精冲。开发期采集约 **47 万** 张牙科图像训练模型。

## 一句话定义

**把相机和 AI 塞进牙刷做齿缝检测——消费品赛道里极高频的「手–臂–口」运动，被机器人社区当作潜在数据采集形态讨论。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AI | Artificial Intelligence | Gap Optical Targeting 齿缝检测 |
| IoT | Internet of Things | Wi-Fi 2.4G + 蓝牙连接 MyDyson App |
| POV | Point of View | 口腔内窥镜式 live view |
| IL | Imitation Learning | 若数据用于机器人，属推测性下游 |
| SDK | Software Development Kit | 无公开机器人数据 SDK |

## 为什么重要（机器人视角）

- **Substack 读法：** 高频刷牙动作 ≈ 丰富 **腕部轨迹 + 接触** 统计；与 [Shift](./shift-app-nyc.md)「服务换数据」同属 **消费品侧数据面**。
- **官方隐私立场：** Dyson 称 live view / auto-jet 时 **不录制、不上传** 图像；与「数据收割」叙事需区分——**以官方政策为准**。

## 核心信息

| 项 | 内容 |
|----|------|
| **发布** | 2026-09-01；巴黎发布 |
| **传感** | 100k pixel macro camera；16M 行代码（官方宣传） |
| **连接** | MyDyson App live view；固件/使用统计可上云 |
| **机器人数据** | **无官方机器人训练计划**；产业评论为推测 |

## 机制与架构图

```mermaid
flowchart LR
    Cam["100k 像素宏距口腔相机 (约 28 fps)"] --> Model["Gap Optical Targeting 本地模型"]
    Train["开发期约 47 万张牙科图像训练"] -.-> Model
    Model -->|"100 ms 内识别齿缝"| Jet["漱口水精冲执行"]
    Cam -->|"Wi-Fi 2.4G + 蓝牙 (不录制/不上传图像)"| App["MyDyson App Live View"]
    App -->|"固件与使用统计"| Cloud["云端同步"]
```

## 核心机制

Dyson CameraJet（2026-09）：带 100k 像素口腔相机与 Gap Optical Targeting AI 的电动牙刷；官方称图像不存云；机器人圈解读为潜在臂部运动数据采集形态。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md)
- [Manipulation](../tasks/manipulation.md)：对应机器人社区将该产品高频手–臂–口日常交互轨迹视为潜在操作数据采集形态的讨论语境。
- [Visual Servoing（视觉伺服控制）](../methods/visual-servoing.md)：对应其以 28 fps 口腔宏距相机实时识别齿缝并在 100 ms 内触发精确喷射执行器的闭环视觉引导控制逻辑。

## 参考来源

- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)
- [Dyson 官方发布](https://www.dyson.com/discover/news/latest/introducing-camerajet)

## 推荐继续阅读

- [humanoid-robot-data-collection-landscape](../queries/humanoid-robot-data-collection-landscape.md)
- [manipulation](../tasks/manipulation.md)
