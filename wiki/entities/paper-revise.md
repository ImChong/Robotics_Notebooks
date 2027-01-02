---
type: entity
project_id: revise
tags: [paper, robot-learning, agibot, sjtu, nju, buaa]
status: complete
updated: 2027-01-02
arxiv: "2612.01887"
project: https://ursulalujun.github.io/ReViSE-Homepage/
code: https://github.com/ursulalujun/ReViSE
original:
  - ../../sources/papers/revise.md
sources:
  - ../../sources/papers/revise.md
  - ../../sources/repos/revise.md
  - ../../sources/sites/revise.md
related:
  - ../methods/dagger.md
  - ../methods/vla.md
summary: "§3–4 用失败片段的关键帧生成物体定位、接近区域和动作相关的纠错问答，过滤质量并给因目标错误却完成其他操作的轨迹重标指令。"
authors:
  - "Xiaoya Lu"
  - "Zhichao Wu"
  - "Sukai Wang"
  - "Zeren Chen"
  - "Wenyuan Xie"
  - "Feng Han"
  - "Runkun Ju"
  - "Xiaowei Cai"
  - "Chiming Liu"
  - "Lu Sheng"
  - "Wei Shan"
  - "Maoqing Yao"
  - "Jing Shao"
  - "Guanghui Ren"
---

# 从专家干预转向纠错视觉监督的迭代策略改进 / ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement

> 署名核对（2027-01-02）：[arXiv:2612.01887v1 作者元数据](https://arxiv.org/abs/2612.01887v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

§3–4 用失败片段的关键帧生成物体定位、接近区域和动作相关的纠错问答，过滤质量并给因目标错误却完成其他操作的轨迹重标指令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VQA | Visual Question Answering | 视觉问答纠错 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 智元机器人、上海交通大学、南京大学、北京航空航天大学、上海人工智能实验室 |
| 论文 | arXiv:2612.01887v1 |

## 核心原理

§3–4 用失败片段的关键帧生成物体定位、接近区域和动作相关的纠错问答，过滤质量并给因目标错误却完成其他操作的轨迹重标指令。纠错问答监督原目标；动作标签应匹配确实执行的行为，不能把失败动作当作原任务专家示范。

```mermaid
flowchart LR
  N0["滚动收集成功与失败"] --> N1
  N1["诊断失败与挑选帧"] --> N2
  N2["纠错视觉问答与已执行目标重标"] --> N3
  N3["动作与问答联合训练"] --> N4
  N4["下一轮验证"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S0 as 迭代脚本 run 读配置并组织轮次
  participant S1 as LIBERO-PRO rollout 收集观测与结果
  participant S2 as annotation 与冻结数据准备
  participant S3 as 训练模块联合动作与 VQA
  participant S4 as evaluate 保存各轮计数
  S0->>S1: 执行轮次并收集轨迹
  S1->>S2: 选择失败片段
  S2->>S3: 准备问答及动作批次
  S3->>S4: 对当前权重评测
```

入口：[scripts/run_libero_iterative_self_improvement.py](https://github.com/ursulalujun/ReViSE/blob/d23fa83f89575b01cb5bb4affb4dde267d64495b/scripts/run_libero_iterative_self_improvement.py)。

## 工程实践

作者已公开可追溯入口。本次仅静态核对源码，未训练、跑仿真或部署真机。

## 评测

表 2 的实体零售工位共 162 次测试，Qwen3.5-VLA 真机成功率由 26.54% 到 51.85%，RFT 为 40.12%；71% 左右是指令遵循率而非任务成功率。评估时同时报成功率和指令遵循率，并保留同起始模型与迭代预算。基线和首轮检查点为仓库待发布项。

## 对比与消融

RFT 只利用成功动作，ReViSE 会从失败补回对原指令有用的视觉监督；不要把相对初始模型的收益和相对 RFT 的收益混在一起。

## 局限与风险

结果只覆盖原文的机器、任务与评测条件；本次收录不构成独立复验。

## 结论

复现时先对齐 **滚动收集成功与失败** 的输入条件，再对照原文结果。

- 单独记录 **动作与问答联合训练** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [DAgger（Dataset Aggregation）](../methods/dagger.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)

## 参考来源

- [revise · papers](../../sources/papers/revise.md)
- [revise · repos](../../sources/repos/revise.md)
- [revise · sites](../../sources/sites/revise.md)

## 推荐继续阅读

- [ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement](https://arxiv.org/abs/2612.01887v1)
