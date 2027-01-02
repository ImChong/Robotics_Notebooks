---
type: entity
project_id: roboteam
tags: [paper, robot-learning, hkust, microsoft]
status: complete
updated: 2027-01-02
arxiv: "2611.22138"
project: https://changxuanfan.github.io/RoboTeam/
code: https://github.com/changxuanfan/RoboTeam
original:
  - ../../sources/papers/roboteam.md
sources:
  - ../../sources/papers/roboteam.md
  - ../../sources/repos/roboteam.md
  - ../../sources/sites/roboteam.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/ai-benchmark-evaluation.md
summary: "§3–4 固定相机与机器人工具，比较单体、层级、去中心化和自适应分工；36 项任务跨搬运、拼图、接力、旋钮四类，工位有 4–16 条机械臂。"
authors:
  - "Changxuan Fan"
  - "Zhongwei Xie"
  - "Boyi Zhang"
  - "Shaoli Hu"
  - "Chang Xu"
  - "Xiyu Ren"
  - "Yufei Li"
  - "Qiao Xiao"
  - "Huihao Jing"
  - "Kawai Chung"
  - "Wenbin Hu"
  - "Hongyu Luo"
  - "Lingyun Xie"
  - "Yisen Gao"
  - "Chunyang Li"
  - "Haoyu Huang"
  - "Wuganjing Song"
  - "Yuxuan Liu"
  - "Chiu Yeung Tang"
  - "Fangneng Zhan"
  - "Xi Yang"
---

# 实时多机械臂视觉多智能体控制基准 / RoboTeam: Benchmarking Vision-Based Multi-Agent Control of Many Robot Arms in Real Time

> 署名核对（2027-01-02）：[arXiv:2611.22138v2 作者元数据](https://arxiv.org/abs/2611.22138v2)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§3–4 固定相机与机器人工具，比较单体、层级、去中心化和自适应分工；36 项任务跨搬运、拼图、接力、旋钮四类，工位有 4–16 条机械臂。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | 运行时工具接口 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 香港科技大学、微软 |
| 论文 | arXiv:2611.22138v2 |

## 核心原理

§3–4 固定相机与机器人工具，比较单体、层级、去中心化和自适应分工；36 项任务跨搬运、拼图、接力、旋钮四类，工位有 4–16 条机械臂。工具调用间等待也消耗仿真时间。

```mermaid
flowchart LR
  N0["设置任务与机械臂权限"] --> N1
  N1["实时仿真持续推进"] --> N2
  N2["智能体读取相机并分派动作"] --> N3
  N3["跟踪对象与同伴并调整"] --> N4
  N4["用物理条件判定任务完成"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S0 as CLI 读取配置和任务目录
  participant S1 as prepare 固化批次与作业
  participant S2 as run 调度任务运行
  participant S3 as 任务环境产生相机和动作反馈
  participant S4 as collect 汇总运行记录
  S0->>S1: 固化作业配置
  S1->>S2: 执行清单
  S2->>S3: 读取观测并发动作
  S3->>S4: 归集运行文件
```

入口：[roboteam/cli.py](https://github.com/changxuanfan/RoboTeam/blob/c5352077d242d04bbee48de7596f7f17402e34d9/roboteam/cli.py)。

## 工程实践

作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。

## 评测

论文图 1 示例对比只提供机器人工具与追加代码工具时完成 13/36 与 28/36；不能脱离对应模型、配置与预算解释。长期任务要同时报任务完成、耗时、模型调用和控制碰撞。全为仿真。论文 §4–5 的自适应编排下，GPT-6.1-sol 与 Claude Opus 5.5 分别完成 28/36 和 27/36 项；前者典型任务约 3.5 小时、2.18 亿输入 token，34% 的原子步骤至少失败一次。耗时与 token 不是每个任务的固定成本。[公开视频集](https://huggingface.co/datasets/RoboTeam-Bench/RoboTeam-Videos)可查部分回放，仓库仍有视频标为待发布；回放不等于完整日志。

## 对比与消融

用同一任务与模型比较只开放机器人接口或另外提供代码工具，控制分工和接口配置。长序列中不能用单步动作准确率取代完整任务完成。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **设置任务与机械臂权限** 的输入条件，再对照原文结果。

- 单独记录 **跟踪对象与同伴并调整** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [roboteam · papers](../../sources/papers/roboteam.md)
- [roboteam · repos](../../sources/repos/roboteam.md)
- [roboteam · sites](../../sources/sites/roboteam.md)

## 推荐继续阅读

- [RoboTeam: Benchmarking Vision-Based Multi-Agent Control of Many Robot Arms in Real Time](https://arxiv.org/abs/2611.22138v2)
