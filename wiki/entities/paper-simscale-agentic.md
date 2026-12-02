---
type: entity
project_id: simscale-agentic
arxiv: "2611.41502"
project: https://simscale-agentic.github.io/
status: complete
updated: 2026-12-02
tags: [paper, sim2real, synthetic-data, bimanual]
summary: "用类别级资产生成器和一条仿真人工示范生成多几何、多姿态的双臂训练数据。"
original:
  - ../../sources/papers/simscale_agentic_arxiv_2611_41502.md
sources:
  - ../../sources/papers/simscale_agentic_arxiv_2611_41502.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-policy-learning.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-real2worlds2real.md
---

# SimScale：用智能体扩展仿真数据并迁移至真机 | SimScale: Agentic Simulation Data Scaling for Sim-to-Real Policy Learning

## 一句话定义

用类别级资产生成器和一条仿真人工示范生成多几何、多姿态的双臂训练数据。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RGB | Red Green Blue | 视觉策略输入 |
| VLM | Vision-Language Model | 资产和演示构造的多模态智能体 |
| IL | Imitation Learning | 用生成轨迹训练策略 |

## 为什么重要

AssetEngine 从类别图像提炼共享结构与几何变化，由覆盖批评器和几何验证器分别反馈；DemoEngine 从原示范提炼过程并编写可移植脚本，之后用 DexMimicGen 改变物体初始姿态并扩展轨迹。

## 核心机制与流程

```mermaid
flowchart LR
    A["类别与检索图像"]
    B["生成器和几何校验"]
    C["单条示范改写及扩增"]
    D["训练策略与真机测试"]
    A --> B --> C --> D
```

## 实验与评测

论文报告三项双臂任务、两种策略架构共逾 5,000 次真机试验；规模由每任务 10 到 160 个资产、1,000 到 16,000 条轨迹时，最高规模三项均超 96%。训练数据来自仿真，但评估在真机且使用一条人类仿真示范。

## 与其他工作对比

[对照：Real2Worlds2Real](paper-real2worlds2real.md)。Real2Worlds2Real 以少量实景观测重建数字孪生后扩展场景；SimScale 从类别级形状分布与已有单条演示出发，着重覆盖物体几何和可执行示范。

## 工程实践

复现应分别记录生成器资产通过率、脚本可迁移率和最终真机结果；把几何规模和每种几何的回放数量分开扫。

## 局限与风险

三项真实任务不等于任意类别和任务的泛化，也不能把总真机试验数理解为各配置分母。本次未确认对应可运行训练仓。

## 结论

这项结果把资产几何多样性与演示覆盖联系起来。复现时应优先验证生成器输出能否稳定支持迁移后的接触，而非只数生成网格。

## 关联页面

- [仿真到真机流程](../methods/sim2real-transfer-workflow.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/simscale_agentic_arxiv_2611_41502.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.41502v1) · [PDF](https://arxiv.org/pdf/2611.41502v1) · [原文 HTML](https://arxiv.org/html/2611.41502v1) · [项目主页](https://simscale-agentic.github.io/)

## 推荐继续阅读

- [Real2Worlds2Real](paper-real2worlds2real.md)
