---
type: entity
project_id: worldphy
arxiv: "2611.34130"
tags: [paper, robotics, zju, nju]
status: complete
updated: 2026-11-30
summary: "对首帧与指令生成的机器人视频，分项预测物理和指令遵从分数及理由。"
project: https://chuziyuan139.github.io/WorldPhy/
code: https://github.com/chuziyuan139/WorldPhy
original:
  - ../../sources/papers/worldphy_arxiv_2611_34130.md
sources:
  - ../../sources/papers/worldphy_arxiv_2611_34130.md
  - ../../sources/repos/worldphy-reward.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ./paper-rehearsalworld.md
  - ../../roadmap/depth-embodied-eval.md
---

# 机器人世界模型的细粒度物理合理性评测 / WorldPhy: Benchmarking Fine-Grained Physical Plausibility of World Models in Robotics

## 一句话定义

对首帧与指令生成的机器人视频，分项预测物理和指令遵从分数及理由。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 视频评审骨干 |
| IF | Instruction Following | 指令遵循 |
| CIC | Contact and Interaction Causality | 接触与交互因果 |
| SMD | Support and Motion Dynamics | 支撑与运动动力学 |

## 核心信息

- **作者／机构：** Ziyuan Chu 等；浙江大学与南京大学
- **提交／版本：** 11 月 25 日；[arXiv:2611.34130v1](https://arxiv.org/abs/2611.34130v1)
- **公开实现：** 官方仓库 379d5db 含评测、评分入口和发布成绩，并链接数据集与权重；未运行 GPU 评分。

## 为什么重要

视觉清晰可以掩饰穿透、抓持滑脱、关节异常和支撑失效。

## 核心原理

1. 用 300 个任务覆盖不同手部、臂数与机位；以六项物理维度与一项指令遵循作为二元判据。
2. 以超过 1.2 万条人工标注训练 WorldPhyReward，基于 Qwen3.5-9B 全参微调并输出理由。
3. 按 task ID 匹配生成视频，报告连续三轮独立评分样本上的分项与全过率。

## 流程总览

```mermaid
flowchart LR
  A["首帧与任务文本"] --> B
  B["世界模型生成视频"] --> C
  C["七维标注或奖励模型"] --> D
  D["分项分数和 7 项全过率"]
```

## 源码运行时序图

以下按公开源码静态核对，未复跑模型。

```mermaid
sequenceDiagram
  actor U as 评测用户
  participant E as evaluation/evaluate.py
  participant S as inference/score.py
  participant V as WorldPhyReward / vLLM
  U->>E: 视频目录加任务 JSON
  E->>E: 校验 ID 并匹配影片及首帧
  loop 三轮相同配置
    E->>S: records.json 及 checkpoint
    S->>V: 视频首帧和指令评分
    V-->>S: 七项判断与理由
    S-->>E: predictions.json
  end
  E-->>U: 综合与分组 CSV 及缺失任务
```

## 实验与评测

论文比较 13 个开、闭源世界模型，薄弱项集中在接触因果及支撑动力学。50 对人工视频偏好对照中评审与人工相符 39 对（78%），最强所比基线为 50%；这不是生成模型的过关率。公开汇总有一模型只覆盖 293/300 个视频，比较需显式注明分母；相同种子和温度三次评审不是策略三次试验。

## 结论

对首帧与指令生成的机器人视频，分项预测物理和指令遵从分数及理由。

- 同时保存逐项原因、缺失视频与评分无效项。
- 与生成阶段直接维持三维结构的 RehearsalWorld 不同，WorldPhy 是视频评审，不输出机器人动作或未来状态。
- 观察评分不能证明真实执行安全或真机成功，评分模型对人类标签的拟合也有分布边界。

## 与其他工作对比

- [RehearsalWorld](paper-rehearsalworld.md)：与生成阶段直接维持三维结构的 RehearsalWorld 不同，WorldPhy 是视频评审，不输出机器人动作或未来状态。

## 工程实践

同时保存逐项原因、缺失视频与评分无效项；低采样可能错过短时穿透，从高频数据复核关键触碰。

## 局限与风险

观察评分不能证明真实执行安全或真机成功，评分模型对人类标签的拟合也有分布边界。

## 关联页面

- [方法背景](../methods/generative-world-models.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 2](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/worldphy_arxiv_2611_34130.md)
- [官方源码归档](../../sources/repos/worldphy-reward.md)

## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.34130v1) · [PDF](https://arxiv.org/pdf/2611.34130v1) · [HTML](https://arxiv.org/html/2611.34130v1)
- [作者提供的入口](https://chuziyuan139.github.io/WorldPhy/)
- [公开实现](https://github.com/chuziyuan139/WorldPhy)
