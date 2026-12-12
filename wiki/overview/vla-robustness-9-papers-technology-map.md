---
type: overview
tags: [overview, survey, vla, action-chunking, embodied-ai, technology-map]
status: complete
updated: 2026-12-12
related:
  - ../entities/paper-sparkvla.md
  - ../entities/paper-revisiting-open-loop-action-chunking.md
  - ../entities/paper-gigabrain-0-7.md
  - ../entities/paper-dual-head-coordination.md
  - ../entities/paper-yopo-minco.md
  - ../entities/paper-gains.md
  - ../entities/paper-reforce.md
  - ../entities/paper-neural-gcs.md
  - ../entities/paper-structrl.md
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ./wam-vla-cross-embodiment-9-papers-technology-map.md
sources:
  - ../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md
  - ../../sources/raw/wechat_embodied_station_9_papers_open_source_2026-08-23.md
original:
  - ../../sources/notes/node-health-inbound-2026-12-12-r19.md
summary: "依据具身智能小站 2026-08-23 九篇盘点，把近期工作读成动作接口决策、基础模型扩展、真实交互反馈与规划加速四组。"
---

# VLA 可执行性与鲁棒性：9 篇论文的阅读坐标

> **本页定位**：为 [具身智能小站 · 9 篇盘点](https://mp.weixin.qq.com/s/CXOf3PU8-H6OzI77vnhZMA)（2026-08-23）提供 **按四类问题组织的阅读坐标**；不复述每篇方法细节。姊妹近期盘点见 [视频–接触–控制（2026-08-22）](./video-contact-control-10-papers-technology-map.md)、[世界模型与真实执行（2026-08-19）](./world-model-exec-10-papers-technology-map.md)、[WAM / VLA / 跨本体（2026-08-28）](./wam-vla-cross-embodiment-9-papers-technology-map.md)。

## 一句话定义

**具身智能正在把策略学习从静态模仿推向可诊断、可适配、可闭环的系统——关键不在单一模型名，而在动作 chunk、探索噪声、人类反馈与规划结构能否稳定复用。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉-语言-动作大模型 |
| GCS | Graphs of Convex Sets | 离散-连续耦合运动规划框架 |
| HIL-RL | Human-in-the-Loop RL | 人类在环强化学习 |
| FM | Flow Matching | 流匹配动作生成 |

## 为什么重要：单独做这张地图的原因

- 公众号把 9 篇放在「更长上下文 → 更可控动作分布 → 真实硬件反馈」同一叙事里。
- 站内已有 VLA、action chunking、retargeting 页面；这张地图把 9 篇与它们放在一起对照。
- **Revisiting Open-Loop** 站内已有完整详情页，可直接点开深读。

## 流程总览

```mermaid
flowchart TB
  subgraph A["动作接口与 chunk"]
    SP["SparkVLA Stop+prefix 统一排序"]
    OL["Revisiting Open-Loop 长上下文 reactive"]
    ST["StructRL 动作空间探索"]
  end
  subgraph B["基础模型扩展"]
    GB["GigaBrain-0.7 三系统架构"]
  end
  subgraph C["真实交互与监测"]
    GA["GAINS 不一致人类干预"]
    RF["ReForce 力觉重定向"]
    DH["Dual-Head 协调与证书"]
  end
  subgraph D["规划与加速"]
    NG["Neural GCS 学习筛路"]
    YM["YOPO-MINCO UAV 改造"]
  end
  DATA[离线数据/长上下文] --> A --> ROB[真机闭环]
  B --> ROB
  C --> ROB
  D --> ROB
```

## 分组索引

### 动作 chunk、闭环与探索噪声

| 论文 | 详情节点 | 读什么 |
|------|----------|--------|
| SparkVLA | [paper-sparkvla](../entities/paper-sparkvla.md) | 层级 VLA 的 Stop 与 action-prefix 联合排序 |
| Revisiting Open-Loop | [paper-revisiting-open-loop-action-chunking](../entities/paper-revisiting-open-loop-action-chunking.md) | 长 open-loop 多因短上下文；够长 \(T_o\) 后 reactive 最优 |
| StructRL | [paper-structrl](../entities/paper-structrl.md) | flow-VLA 在线 RL 的结构化动作空间探索 |

### 具身基础模型规模化

| 论文 | 详情节点 | 读什么 |
|------|----------|--------|
| GigaBrain-0.7 | [paper-gigabrain-0-7](../entities/paper-gigabrain-0-7.md) | 三系统架构 + 37k 小时数据 + System-3 世界模型 |

### 人类反馈、力觉与策略监测

| 论文 | 详情节点 | 读什么 |
|------|----------|--------|
| GAINS | [paper-gains](../entities/paper-gains.md) | 不一致干预信号的分布 RL 建模 |
| ReForce | [paper-reforce](../entities/paper-reforce.md) | 从运动重定向到力觉重定向 |
| Dual-Head Coordination | [paper-dual-head-coordination](../entities/paper-dual-head-coordination.md) | 双 flow 头协调与 collapse certificate |

### 规划加速与 aerial 改造

| 论文 | 详情节点 | 读什么 |
|------|----------|--------|
| Neural GCS | [paper-neural-gcs](../entities/paper-neural-gcs.md) | 神经候选 + 排序加速 GCS |
| YOPO-MINCO | [paper-yopo-minco](../entities/paper-yopo-minco.md) | MINCO 分段与多同伦改造 YOPO |

## 关联页面

- [VLA](../methods/vla.md)
- [Action Chunking](../methods/action-chunking.md)
- [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md)
- [模仿学习](../methods/imitation-learning.md)

## 工程实践

对动作块问题，按闭环执行步数分组并记录偏差首次出现在哪一步；对人类反馈方法，另报触发频率和有/无帮助条件的成功率。

## 局限

论文的仿真、真实操作和规划计算实验各自成立；不能以同一成功率排序，也不能把项目页当成开源实现。

## 参考来源

- [本轮原文核对](../../sources/notes/node-health-inbound-2026-12-12-r19.md)

- [wechat_embodied_station_9_papers_open_source_2026-08-23](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md)

## 推荐继续阅读

- [具身智能小站原文](https://mp.weixin.qq.com/s/CXOf3PU8-H6OzI77vnhZMA)
