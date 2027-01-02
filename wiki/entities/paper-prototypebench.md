---
type: entity
project_id: prototypebench
tags: [paper, robot-learning, bupt, cuhk-sz, ucas]
status: complete
updated: 2027-01-02
arxiv: "2612.13404"
project: https://pbench-team.github.io/PrototypeBench/
code: https://github.com/PBench-Team/PBench-VLA-Sim
original:
  - ../../sources/papers/prototypebench.md
sources:
  - ../../sources/papers/prototypebench.md
  - ../../sources/repos/prototypebench.md
  - ../../sources/sites/prototypebench.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-simulation-integration.md
summary: "§3–4 与附录 A–B 区分 PBench-VLA 策略执行和 PBench-VLM 过程理解；后者还区分给定画面证据判定与全视频事件检索。"
authors:
  - "Guoyang Xia"
  - "Kun Peng"
  - "Zeyu Liao"
  - "Chenbo Lü"
  - "Haofu Yu"
  - "Shuwen Zhang"
  - "Yueyan Li"
  - "Haibo Wang"
  - "Dapeng Li"
  - "Zundi Ke"
  - "Mengke Cui"
  - "Guanlin Li"
  - "Hongjin Ji"
  - "Luoyang Sun"
  - "Fengfa Li"
  - "Lei Ren"
  - "Xiaojie Wang"
  - "Caixia Yuan"
  - "Fangxiang Feng"
---

# 可复现场景、自动换景与过程理解的真机机器人评测 / PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding

> 署名核对（2027-01-02）：[arXiv:2612.13404v1 作者元数据](https://arxiv.org/abs/2612.13404v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§3–4 与附录 A–B 区分 PBench-VLA 策略执行和 PBench-VLM 过程理解；后者还区分给定画面证据判定与全视频事件检索。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 视频过程判读 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 北京邮电大学、香港中文大学（深圳）、理想汽车、中国科学院自动化研究所、中国科学院大学 |
| 论文 | arXiv:2612.13404v1 |

## 核心原理

§3–4 与附录 A–B 区分 PBench-VLA 策略执行和 PBench-VLM 过程理解；后者还区分给定画面证据判定与全视频事件检索。固定托盘、摆位和顺序后，评测仍需保留视频和裁决依据。

```mermaid
flowchart LR
  N0["托盘与夹具固定场景"] --> N1
  N1["换景组件复位"] --> N2
  N2["策略在指定局面执行"] --> N3
  N3["按带先决条件的子任务评分"] --> N4
  N4["过程视频复核与对应仿真对照"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S0 as so101-sim-robot CLI 加载参数
  participant S1 as selected_trials 选案例
  participant S2 as pbench runner 执行 SO-101 MuJoCo 仿真
  participant S3 as 规则评分并写入结果
  participant S4 as 聚合各试次与种子
  S0->>S1: 索引布局与种子
  S1->>S2: 派发案例
  S2->>S3: 评分并存储
  S3->>S4: 汇总结果
```

入口：[src/so101_sim_robot/cli.py](https://github.com/PBench-Team/PBench-VLA-Sim/blob/0c011a18b11f1f65ac8467d1a20e68edc4719387/src/so101_sim_robot/cli.py)。

## 工程实践

作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。 PBench-Hardware、PBench-VLM 和 PBench-VLA-Sim 是独立组件，图中只追踪仿真。

## 评测

§5 论文报告 180 次连续换景成功；五种策略共 135 次真机试验，仿真与真机得分相关 0.81，但局部排名翻转。工程验收分别记录换场可靠性、机器人任务分和视频审计质量，不将它们合成一个成功率。

## 对比与消融

同一机器人与任务条件下，将自动换景、仿真排名和真机测评分别验收。过程视频重放验证评分器，不是直接验证策略运行。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **托盘与夹具固定场景** 的输入条件，再对照原文结果。

- 单独记录 **按带先决条件的子任务评分** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)

## 参考来源

- [prototypebench · papers](../../sources/papers/prototypebench.md)
- [prototypebench · repos](../../sources/repos/prototypebench.md)
- [prototypebench · sites](../../sources/sites/prototypebench.md)

## 推荐继续阅读

- [PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding](https://arxiv.org/abs/2612.13404v1)
