---
type: entity
project_id: leapbot-ce
tags: [paper, robot-learning, hkust-gz, hkust, seu]
status: complete
updated: 2027-01-02
arxiv: "2612.13438"
code: https://github.com/LeapWM/leapbot-ce
original:
  - ../../sources/papers/leapbot-ce.md
sources:
  - ../../sources/papers/leapbot-ce.md
  - ../../sources/repos/leapbot-ce.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
summary: "§3 将 K/V 上下文压成规划 token；边缘 1.02B 动作专家用当前观测接地，对同一当前动作目标用新鲜和延迟上下文训练，既看缓存年龄也保留机器人独立上下文。"
authors:
  - "Daojie Peng"
  - "Pei Liu"
  - "Nan Zheng"
  - "Zheng Li"
  - "Lang Zhang"
  - "Mingyue Feng"
  - "Yaonong Wang"
  - "Jun Ma"
---

# 异步世界动作模型的云边接口学习 / LeapBot-CE: Learning Cloud-Edge Interfaces for Asynchronous World Action Models

> 署名核对（2027-01-02）：[arXiv:2612.13438v2 作者元数据](https://arxiv.org/abs/2612.13438v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§3 将 K/V 上下文压成规划 token；边缘 1.02B 动作专家用当前观测接地，对同一当前动作目标用新鲜和延迟上下文训练，既看缓存年龄也保留机器人独立上下文。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| KV | Key and Value | 注意力键值缓存 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 香港科技大学（广州）、零跑汽车、香港科技大学、东南大学 |
| 论文 | arXiv:2612.13438v1 |

## 核心原理

§3 将 K/V 上下文压成规划 token；边缘 1.02B 动作专家用当前观测接地，对同一当前动作目标用新鲜和延迟上下文训练，既看缓存年龄也保留机器人独立上下文。

```mermaid
flowchart LR
  N0["云端按机器人生成规划缓存"] --> N1
  N1["压缩规划 token 异步发送"] --> N2
  N2["边缘恢复上下文并读取当前观测"] --> N3
  N3["动作专家生成与执行动作块"] --> N4
  N4["通过新鲜与陈旧成对监督适配"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S0 as LIBERO manager 生成任务并派发 worker
  participant S1 as delayed evaluator 缓存机器人当前观测
  participant S2 as ObservationDelayHistory 选取旧云端输入
  participant S3 as 策略用旧计划与当前条件预测
  participant S4 as 仿真应用动作并统计结果
  S0->>S1: 分配任务
  S1->>S2: 按传入历史采样
  S2->>S3: 传入延迟上下文
  S3->>S4: 执行动作
```

入口：[experiments/libero/run_libero_manager.py](https://github.com/LeapWM/leapbot-ce/blob/50c2c2b7a25c8e3918f94d5b408804da121b34a7/experiments/libero/run_libero_manager.py)。

## 工程实践

作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。

## 评测

§4 与附录：40 个环境步延迟下 LIBERO 70.7%，无成对陈旧上下文监督为 4.4%；70.7% 是绝对成功率不是相对保留率。论文另有指定设备与受控网络实测，不能把仿真延迟扫描视作现场 Wi-Fi SLA。分别监测有效上下文年龄、重规划时间和最差延迟。

## 对比与消融

同一个延迟设定比较成对年龄训练与普通新鲜条件训练，同时保留当下观测。单看发送的数据体积不能证明动作对延迟鲁棒。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **云端按机器人生成规划缓存** 的输入条件，再对照原文结果。

- 单独记录 **动作专家生成与执行动作块** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [Action Chunking（动作块输出）](../methods/action-chunking.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)

## 参考来源

- [leapbot-ce · papers](../../sources/papers/leapbot-ce.md)
- [leapbot-ce · repos](../../sources/repos/leapbot-ce.md)

## 推荐继续阅读

- [LeapBot-CE: Learning Cloud-Edge Interfaces for Asynchronous World Action Models](https://arxiv.org/abs/2612.13438v1)
