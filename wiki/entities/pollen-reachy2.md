---

type: entity
tags: [humanoid, mobile-manipulator, open-source, pollen, reachy, embodied-ai, huggingface]
status: complete
updated: 2026-12-12
related:
  - ./humanoid-robot.md
  - ./pollen-microduck.md
  - ../overview/robot-open-source-wechat-issue02-curator.md
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/inbound200-20261212-297-pollen-reachy2.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md
summary: "Pollen Robotics Reachy2：面向具身 AI 的开源模块化移动人形，双臂 + 全向底盘 + VR 遥操作；官方文档、GitHub 组织与 Hugging Face 模型/数据集并列维护。"
original: ../../sources/repos/inbound200-20261212-297-pollen-reachy2.md
---

# Pollen Reachy2

## 一句话定义

**Reachy2** 是 **Pollen Robotics** 推出的 **开源模块化移动人形**：强调 **仿人双臂、全向移动、VR 遥操作** 与 **软硬件全开放**；主线文档在 **[docs.pollen-robotics.com](https://docs.pollen-robotics.com/)**，代码与示例在 GitHub **[pollen-robotics](https://github.com/pollen-robotics?q=reachy2&type=all&language=&sort=)**，模型与演示空间在 **[Hugging Face · pollen-robotics](https://huggingface.co/pollen-robotics)**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AI | Artificial Intelligence | 人工智能 |
| SDK | Software Development Kit | 软件开发工具包 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **具身 AI 研究栈**：同时覆盖 **真机 SDK、仿真、遥操作与 HF 资产**，适合作为 **VLA / 模仿学习** 的整机实验入口之一。
- **与移动操作耦合**：底盘 + 双臂使任务定义天然落在 **loco-manipulation** 交集。

## 开源入口（策展摘录）

| 类型 | 链接 |
|------|------|
| 官方文档 | [docs.pollen-robotics.com](https://docs.pollen-robotics.com/) |
| GitHub 组织 | [pollen-robotics（筛选 reachy2）](https://github.com/pollen-robotics?q=reachy2&type=all&language=&sort=) |
| Hugging Face | [huggingface.co/pollen-robotics](https://huggingface.co/pollen-robotics) |

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    H["Reachy2 硬件平台 (仿人双臂 + 全向底盘)"] --> T["VR 遥操作与真机 SDK (GitHub pollen-robotics)"]
    D["官方文档与仿真 (docs.pollen-robotics.com)"] --> T
    T --> HF["模型与数据集 (Hugging Face pollen-robotics)"]
    HF --> R["具身 AI 研究 (VLA / 模仿学习 / Loco-Manipulation)"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：原始策展仅记录 `pollen-robotics` 组织筛选与 Hugging Face 入口，`docs.pollen-robotics.com` 静态首页仅含文档索引，未锁定单一核验源码入口。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [人形机器人](./humanoid-robot.md)
- [Pollen Microduck](./pollen-microduck.md) — 同一机构的桌面双足；软件开源、整机预售
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Manipulation](../tasks/manipulation.md)
- [机器人开源宝库（微信策展第02期）索引](../overview/robot-open-source-wechat-issue02-curator.md)

## 推荐继续阅读

- Pollen 官方文档中 **Simulation / Teleoperation** 章节（版本以站点为准）

## 参考来源

- [原文核对摘要](../../sources/repos/inbound200-20261212-297-pollen-reachy2.md)：官方 Python SDK 的 README 分开描述带 mock 的离线测试和需要连接仿真机器人的在线测试，并明确常规 CI 运行离线组。CI 通过不说明已执行仿真或真机；本次核对 Python SDK 的公开接入，不声称读过所有 ROS 2 和硬件固件。

- [wechat_jixie_robot_open_source_treasury_issue02_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue02_10_robots.md)
