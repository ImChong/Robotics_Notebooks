---
type: entity
tags: ['paper', 'dexterous-manipulation', 'retargeting', 'force-control', 'teleoperation']
status: complete
updated: 2026-12-12
arxiv: "2608.15560"
related:
  - ../concepts/motion-retargeting-pipeline.md
  - ../tasks/manipulation.md
  - ../concepts/dexterous-kinematics.md
  - ../overview/vla-robustness-9-papers-technology-map.md
original: ../../sources/papers/last500-20261212-524.md
sources:
  - ../../sources/papers/last500-20261212-524.md
  - ../../sources/papers/reforce_arxiv_2608_15560.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md
  - ../../sources/sites/reforce.md
summary: "ReForce（arXiv:2608.15560，UCSD 等）：力觉重定向——运动学 residual + 仿真力跟踪器；纸杯/夹钳接触任务；截至入库日未开源。"
---

# ReForce

**ReForce: Learning Force-aware Retargeting for Dexterous Manipulation**（[arXiv:2608.15560](https://arxiv.org/abs/2608.15560)，[项目页](https://wuyuhang-eai.github.io/reforce/)）——UC San Diego（Xiaolong Wang 组）等。

## 一句话定义

**灵巧操作的数据迁移核心不只是像人动，还要像人接触。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ACT | Action Chunking Transformer | 模仿学习策略基线 |
| FSR | Force Sensing Resistor | 指尖力传感 |
| GMR | General Motion Retargeting | 运动学重定向基线 |

## 为什么重要

- 纳入 [具身智能小站 2026-08-23 九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md) 的「长视野 VLA → 动作分布 → 真实交互」主线。
- 开源状态（入库日）：**未开源**。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | UC San Diego（Xiaolong Wang 组）等 |
| **出处** | arXiv:2608.15560（2026-08） |
| **开源** | **未开源** |

### 流程总览

```mermaid
flowchart LR
  obs[观测/指令] --> core[核心方法模块]
  core --> act[动作/规划输出]
  act --> rob[仿真或真机闭环]
```

## 评测

| 项 | 内容 |
|----|------|
| **主结果** | 仿真与真机纸杯抓取、夹钳操作；降低力跟踪误差并增强多指接触参与。 |

- 数据出处：[ingest 摘录](../../sources/papers/reforce_arxiv_2608_15560.md)。

## 对比

表 1 以纸杯真机试验对比直接重放和加入力觉后的执行。表 2 的任务指标同时要求完成动作且不超过规定力阈值，因此不能与只按抓取是否完成的结果直接横比。

## 结论

**力觉重定向应作为人类示范到机器人执行之间的独立接口层。**

- 在运动学重定向上预测力 residual
- 大规模仿真交互训练通用 force tracker
- 支持在线力觉遥操作与离线数据翻译
- Manus 手套 + FSR 真机栈
- 项目页截至入库日无 GitHub

## 源码运行时序图

**不适用**（截至 **2026-08-23**）：项目页未列可运行代码仓库。

## 关联页面

- [motion-retargeting-pipeline](../concepts/motion-retargeting-pipeline.md)
- [manipulation](../tasks/manipulation.md)
- [dexterous-kinematics](../concepts/dexterous-kinematics.md)
- [vla-robustness-9-papers-technology-map](../overview/vla-robustness-9-papers-technology-map.md)

- [机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：对照相关方法与适用场景。

## 参考来源

- [固定一手资料核对](../../sources/papers/last500-20261212-524.md)

- [reforce_arxiv_2608_15560](../../sources/papers/reforce_arxiv_2608_15560.md)
- [reforce](../../sources/sites/reforce.md)
- [wechat_embodied_station_9_papers_open_source_2026-08-23](../../sources/blogs/wechat_embodied_station_9_papers_open_source_2026-08-23.md)

## 推荐继续阅读

- [arXiv:2608.15560](https://arxiv.org/abs/2608.15560)
- [项目页](https://wuyuhang-eai.github.io/reforce/)


## 核心原理

表 1 单独比较真实纸杯抓取的直接重放与力感知控制，表 2 将学到的参考用于真机，并要求完成任务和不过力才算成功。


## 原文边界核对

表 1 单独比较真实纸杯抓取的直接重放与力感知控制，表 2 将学到的参考用于真机，并要求完成任务和不过力才算成功。

力安全是该协议的阈值事件，不等于对其他材料夹持的通用保证。

## 工程实践

力安全是该协议的阈值事件，不等于对其他材料夹持的通用保证。


## 局限与风险

力安全是该协议的阈值事件，不等于对其他材料夹持的通用保证。
