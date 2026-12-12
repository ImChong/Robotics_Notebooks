---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/wuji-description.md
summary: "wuji-description 提供 Wuji Hand、Hand 2 与 Glove 的描述资源，覆盖 URDF、MJCF 及其他生态格式。"
institutions:
  - wuji-robotics
original:
  - ../../sources/repos/wuji-description.md
---

# 舞肌机器人模型资产：wuji-description

## 一句话定义

wuji-description 提供 Wuji Hand、Hand 2 与 Glove 的描述资源，覆盖 URDF、MJCF 及其他生态格式。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

不同格式的关节、材料和碰撞设置要按同一设备版本比较；加载资产不等于真机驱动或训练环境已可用。

## 核心原理

ROS 显示入口读取指定手侧的 ROS URDF，启用 robot_state_publisher、joint_state_publisher_gui 与 RViz；其它格式的加载路径见当前 README。

## 源码运行时序图

以下为[固定提交](https://github.com/wuji-technology/wuji-description/tree/9d718e1f9cec3f2916094d2a53d4abc2240505d9)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as ROS 显示启动
    participant B as 手侧 URDF 与状态节点
    participant C as RViz
    A->>B: 读取指定模型的机器人描述
    B->>C: 组织关节状态与变换
    C-->>A: 显示选定手侧姿态
```

## 工程实践

对齐 Hand 代次、左右手和格式；跨平台比较时分别检查关节序、姿态和碰撞过滤，不把可视模型当作验证动力学。

## 局限与风险

- 此处检查的是模型资产与 ROS 显示入口，没有运行仿真或校验实体关节精度。
- 根目录 MIT；外部依赖与未随仓分发的材料不因模型许可自动取得授权。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/wuji-description.md)
- [官方项目仓库](https://github.com/wuji-technology/wuji-description)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/wuji-technology/wuji-description/blob/9d718e1f9cec3f2916094d2a53d4abc2240505d9/hand/body/package.xml)
