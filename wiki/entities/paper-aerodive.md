---
type: entity
project_id: paper-aerodive
project: https://github.com/Admire-ljb/AeroDive
code: https://github.com/Admire-ljb/AeroDive
arxiv: "2612.30655"
status: complete
updated: 2026-12-26
tags: [zju, buaa, paper, vision-language-navigation, robot-use-agent, simulation]
summary: "AeroDive 在 TravelUAV/AirSim 中将通用视觉电脑操作智能体接入模拟无人机，以语言查询和多视角反馈分析目标搜索及停止失败。"
original: ../../sources/papers/paper-aerodive-2026-12-26.md
sources:
  - ../../sources/papers/paper-aerodive-2026-12-26.md
  - ../../sources/repos/paper-aerodive-2026-12-26.md
related:
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ../tasks/vision-language-navigation.md
---

# AeroDive：Skydive 零样本航空视觉语言导航（仿真）

## 一句话定义

AeroDive 在 TravelUAV/AirSim 中将通用视觉电脑操作智能体接入模拟无人机，以语言查询和多视角反馈分析目标搜索及停止失败。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| UAV | Unmanned Aerial Vehicle | 无人飞行器 |
| VLN | Vision Language Navigation | 视觉语言导航 |
| SR | Success Rate | 任务成功率 |
| SPL | Success weighted by Path Length | 路径长度加权成功率 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 浙江大学、北京航空航天大学 |

## 为什么重要

这项研究的价值在于区分局部运动跟踪和目标语义判断失败，以及区分停表实验与持续运行时钟。

## 核心原理

仿真中智能体读取语言、多视角和反馈，模拟器执行已核验请求后返回新的观察；评测只在满足明确终止标准时计成功。论文另行推导持续运行条件，不是实时硬件实证。

## 流程总览

```mermaid
flowchart TD
  A["仿真观察与语言目标"] --> B["Skydive 高层判断"]
  B --> C["仿真动作接口"]
  C --> D["AirSim 回馈"]
  D --> A
  D --> E["独立评分"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as aerodive CLI
  participant T as travel_session
  participant A as AirSim
  participant M as Skydive
  E->>T: 载入模拟任务
  T->>A: 读取观察并暂停
  T->>M: decision_link 请求
  M-->>T: 决策结果
  T->>A: 交由仿真接口执行
  A-->>T: 更新状态
  T->>T: 导出记录与评分
```

## 工程实践与评测对比

只作模拟评测证据核查：区分 SR、SPL、oracle SR，区分一张地图、跨地图开发集、全划分（未完成）。对照论文附录 D 的任务复用敏感性。

原文表 1、表 8 报告 AeroDive 在单张地图的 19 个任务中完成 11 个，SPL 为 50.21%。TravelUAV 基线使用全划分的 629 个任务，比较前需要对齐任务集合。去掉 14 个与早期开发重复的任务后，剩余 5 个任务完成 2 个。 [原文归档](../../sources/papers/paper-aerodive-2026-12-26.md)

## 结论

**结果是仿真子集的阶段性证据，不是通用航空任务能力。**

1. 观察成功与合法停止需要分别统计。
2. 同一任务集和时钟条件才适合直接比较。
3. 不把开发集和旧任务重复使用当成独立新样本。

## 局限与风险

没有真机或正常实时连续飞行验证；单地图19样本、每任务一次，存在开发复用。原始日志不全、Skydive 服务不可固定。README 的强宣称不是全基准结论。

## 关联页面

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)

## 参考来源

- [原始资料归档](../../sources/papers/paper-aerodive-2026-12-26.md)
- [官方源码核验](../../sources/repos/paper-aerodive-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://github.com/Admire-ljb/AeroDive)
