---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "2105.08328"
summary: "用包含楼梯的随机地形训练，比较记忆型与无记忆策略。LSTM 从时序本体信息推断接触后状态，不等于重建显式地形图。"
related:
  - ../methods/policy-optimization.md
  - ../methods/sim2real-transfer-workflow.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_2105_08328.md
  - ../../sources/papers/pai_awesome_2105_08328_cassie-bipedal-locomotion.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_2105_08328.md
---

# Cassie Bipedal Locomotion · 本体感知 Cassie：无需外部地形传感器的双足登阶

## 一句话定义

用包含楼梯的随机地形训练，比较记忆型与无记忆策略。LSTM 从时序本体信息推断接触后状态，不等于重建显式地形图。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| LSTM | Long Short-Term Memory，长短期记忆网络 |
| MLP | Multilayer Perceptron，多层感知机 |

## 为什么重要

它把记忆用在外部传感器缺失时的状态估计上，与用深度图提前识别台阶是两条路线。

## 流程总览

```mermaid
flowchart LR
    TR["地形随机化<br/>随机楼梯 1-8 级 + 微小坡度"] --> SIM["MuJoCo 仿真训练<br/>PPO（KL 阈值终止）+ mirror loss"]
    DR["动力学随机化<br/>阻尼 / 质量 / 摩擦 / 编码器偏移 / 执行频率"] --> SIM
    RW["奖励：沿用 [13] 的脚力/脚速度框架<br/>无楼梯专用奖励项"] --> SIM
    SIM --> POL["LSTM 策略<br/>2 层 × 128"]
    OBS["状态 s_t<br/>骨盆姿态四元数 / 角速度<br/>关节位置与速度<br/>操作员指令：前进 / 侧向速度、转向率<br/>步态时钟 p（由相位 φ 生成）"] --> POL
    POL --> ACT["动作 a_t（40 Hz，11 维）"]
    ACT --> PD["10 维关节 PD 目标<br/>2 kHz PD 控制器"]
    ACT --> CLK["时钟增量 δ_t<br/>φ 更新"]
    CLK -.-> OBS
    PD --> HW["Cassie 真机执行<br/>仅本体感知，无外部感知"]
    SIM -. "sim-to-real 部署" .-> HW
```

图依据：§3–5、楼梯配置图、仿真及真机结果和讨论。这是论文方法图，不是源码运行时序图。

## 评测与指标

在选择的 Stair LSTM 真机评测中，论文报告上楼成功率 80%、下楼 100%；这是指定楼梯与测试口径下的结果，不等于对任意楼梯泛化。

## 工程实践

对上、下楼梯单独报告试验，并与平地训练策略比较；区分初次接触、绊脚后恢复和完整通过。

## 局限与复现状态

无外部观测并不等于能预知看不见的悬空或移动障碍；未核实匹配该文的完整公开训练代码。

## 与其他工作对比

不同于固定状态机或单条参考，任务条件策略能用实测状态调整对命令的响应。

## 结论

Cassie 的实机结果依赖这一平台、观测和执行接口，不能直接当作新本体配方。

## 关联页面

- [Policy Optimization](../methods/policy-optimization.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Locomotion](../tasks/locomotion.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/2105.08328v1)
- [原文核对记录](../../sources/papers/primary_pai_2105_08328.md)
- [pai_awesome_2105_08328_cassie-bipedal-locomotion.md](../../sources/papers/pai_awesome_2105_08328_cassie-bipedal-locomotion.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/2105.08328v1)
- [Policy Optimization](../methods/policy-optimization.md)
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
