---
type: entity
project_id: continual-rua
arxiv: "2612.31068"
status: complete
updated: 2026-12-22
tags: [paper, robotics, buaa, bigai]
summary: "固定推理模型与机器人执行器，将连续感知、事件推送和操作证据留在共享世界状态中，跨任务乃至会话重启复用。"
original:
  - ../../sources/papers/continual-rua-arxiv-2612-31068.md
sources:
  - ../../sources/papers/continual-rua-arxiv-2612-31068.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/robot-navigation-workflow.md
---

# Continual RUA：让移动操作代理跨任务保留物理证据 / From Episodic to Continual Robot-Use Agents for Long-Horizon Mobile Manipulation

## 一句话定义

固定推理模型与机器人执行器，将连续感知、事件推送和操作证据留在共享世界状态中，跨任务乃至会话重启复用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具协调移动与操作 |
| BEV | Bird’s-Eye View | 用于定位、浏览历史和导航的鸟瞰地图 |
| RGB-D | Red Green Blue and Depth | 带位姿索引的图像与深度证据 |

## 为什么重要

机器人完成上一单后，物体位置会变化；Agent 换会话不应把物理世界重置。必须知道被看到、被移动以及确认所在位置分别是哪一条证据。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 北京航空航天大学、北京通用人工智能研究院（BIGAI） |
| 作者 | Chenxin Ma、Xin Liu、Hao Jing、Zhihao Zhang、Zeyu Zhang、Ziyuan Jiao |
| 版本 | [arXiv:2612.31068v1](https://arxiv.org/abs/2612.31068v1) |

## 核心原理

共享 BEV 把可观测区域、位姿和历史视图绑定在一起；动作、查询异步执行，完成、失败或命中事件主动送回代理。运行时存带位姿的 RGB-D 关键帧，并把拾放前后证据和操作修改区域联接。后续检索可标明历史视图与某次修改是否相交；对候选帧按需分割、反投影并在导航到达后重确认。会话可清空对话和工作区，保留真实状态与世界记忆。

### 流程总览

```mermaid
flowchart TD
  A["顺序新任务"]
  A --> B["共享鸟瞰图与异步动作"]
  B --> C["持续记录关键帧和操作"]
  C --> D["查询历史证据与状态变化"]
  D --> E["到达复核并把结果留给下一单"]
```

## 工程实践

平台 SDK 建议分开测事件推送和记忆：关掉记忆时，较少模型调用不一定节省机器人路程。设计跨任务测试时，让 T1 移动物体而 T2 才提出使用它；另测会话重置但不重置物理状态。

## 评测与证据

Isaac Sim 三个场景各 8 个顺序任务，每配置 15 条任务链合计 120 次尝试。连续会话完成率 91.7%→99.2%，路程 192.17→139.29 m，响应和 token 分别少 62.3% 和 77.9%。HabitatGS 单独评估终身导航。

## 与记忆基线对比

清空会话时，Continual RUA 的完成率为 95.0%，适配后的 3D-Mem 和 DovSG 分别为 85.0% 和 87.5%。关闭证据记忆的配置完成率为 91.7%，路程为 218.46 m。评估跨任务记忆时可同时检查任务完成率与重复搜索的路程代价。

## 结论

- 是否缩短路程与是否减少请求分别测。
- 检查能否标记过期证据并链接到实际改变它的动作。
- 成功率只适用于理想化拾放、顺序任务与指定场景协议。

## 局限与风险

仿真用 1.5 m 范围内的理想化拾放动作，不包含真机抓取不确定性；未给端到端延迟。论文只覆盖少量场景，未观测的人或其他代理移动物体仍可能使证据过期。未核实官方代码发布。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [机器人导航流程](../methods/robot-navigation-workflow.md)

## 参考来源

- [论文全文与读到的范围](../../sources/papers/continual-rua-arxiv-2612-31068.md)


## 推荐继续阅读

- [相关一手技术资源](https://arxiv.org/abs/2611.06475)
