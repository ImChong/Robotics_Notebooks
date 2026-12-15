---
type: entity
project_id: interharness
project: https://zhuyf456.github.io/InterHarness/
tags: [agentic, humanoid, loco-manipulation, synthetic-data]
status: complete
updated: 2026-12-16
original:
  - ../../sources/sites/interharness-project.md
sources:
  - ../../sources/sites/interharness-project.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/robot-agent-harness.md
summary: "InterHarness 让编码智能体组合可复用技能，在仿真中按目标机体合成人形灵巧移动操作轨迹，并用可执行检查筛选数据。"
---

# InterHarness：用编码智能体合成人形灵巧移动操作数据 | Agentic Synthesis of Diverse Dexterous Humanoid Loco-Manipulation

## 一句话定义

InterHarness 把任务写成可运行的技能程序，在仿真里生成并检查动作样本，不需要为每个任务采集人类示范。它的产物是轨迹数据，不是直接操纵真机的智能体。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 看渲染回放并提出问题的视觉语言模型 |
| SMPL-X | SMPL eXpressive | 项目展示的参数化人体，不是第三款实体机器人 |

## 为什么重要

人体动作重定向能搬运姿态，却不自动搬运接触。换了手和物体几何，手指可能穿进去，物体也可能在没有可靠支撑时随轨迹移动。InterHarness 先按目标机体的手建立抓取，再合成手和全身共同完成任务的轨迹。

## 核心机制

技能程序从物体坐标系下的抓取锚点与场景出发，规划根部路径和腕部目标，再由全身跟踪器生成身体动作。合成后执行物理与任务检查；视觉评审查看渲染，智能体将发现的问题转成新检查或修订程序。检查过的技能可复用到新任务，进而改变抓取和目的地做数据扩增。

```mermaid
flowchart LR
    A["场景、目标机体与任务"] --> B["组合已有技能并编写任务程序"]
    B --> C["抓取锚点、根部路径与腕目标"]
    C --> D["全身跟踪与仿真合成"]
    D --> E["可执行检查与渲染评审"]
    E -->|"失败：修订技能或补检查"| B
    E -->|"通过"| F["保留轨迹并扩增"]
```

## 工程实践

例如合成「把物品放入洗衣机」，应分别确认取物、移动、放入和关门，而不是只看最终画面。验收数据前，还应按机体核对关节约定、相机帧与动作同步、接触信息及资产许可。项目页演示仓只负责展示，不能当成生成管线使用。

## 项目页报告的结果

在本次核对的项目页摘要中，作者报告一周编写了 60 多个任务程序，得到 70 多小时通过检查的全身数据，涉及 G1、H2 和 SMPL-X。G1 上相对于经 UMR 重定向的 GRAB 和 OMOMO，项目页报告手物穿透帧占比从 30%–46% 降到不足 1%，运输中物体悬浮帧占比从 10%–35% 降到至多 1%。这是作者的仿真数据质量比较，不是策略成功率，也不是已核实的公开数据下载量。

## 局限

论文正文和可运行合成代码未确认公开。Hugging Face 已有数据集条目，但未核实文件范围与许可，不能把项目总量视为下载量。未独立重跑合成、评测或真机。项目页的两个仿真人形机体加一个人体模型也不构成三台真机验证。

## 关联页面

- [人形移动操作](../tasks/loco-manipulation.md)：技能需要同时协调移动、姿态和手物接触。
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：这里的智能体编写数据生成程序，不承担实时真机控制。

## 参考来源

- [作者项目页与演示](https://zhuyf456.github.io/InterHarness/) · [作者数据集条目](https://huggingface.co/datasets/yufeizhu/InterHarness) · [来源与口径归档](../../sources/sites/interharness-project.md)

## 推荐继续阅读

先看项目页 Method 与 Data map，把技能生成过程、样本检查和展示回放分开理解。
