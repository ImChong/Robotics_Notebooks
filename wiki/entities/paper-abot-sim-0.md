---
type: entity
project_id: abot-sim-0
arxiv: "2612.45318"
project: https://abot-world.amap.com/simulation-assets
tags: [paper, sim-ready, sim-to-real, simulation-assets, synthetic-data, manipulation]
status: complete
updated: 2026-12-30
summary: "高德 AMAP CV Lab 构建部件级可编辑仿真资产与自动轨迹生成，3520个物体和34个场景；OpenWAM仿真任务微调上架及取货真机91.67%。"
original: ../../sources/papers/abot_sim_0_arxiv_2612_45318.md
sources:
  - ../../sources/papers/abot_sim_0_arxiv_2612_45318.md
related:
  - ./paper-abot-world-05.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-simulation-integration.md
---

# ABot-Sim 0：从可编辑仿真资产到真机操作

[论文](https://arxiv.org/abs/2612.45318) · [资产项目页](https://abot-world.amap.com/simulation-assets) · [数据入口](https://physical-ai-data.amap.com/?lang=zh)

## 一句话定义

用部件级物体与场景资产构建 Isaac Sim 可交互环境，再把遥操作或 Agent 编写的任务程序变成批量仿真示范，微调 OpenWAM 并评估真实双臂机器人。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| USD | Universal Scene Description | 统一场景描述 |
| SDF | Signed Distance Field | 符号距离场 |
| WAM | World-Action Model | 世界动作模型 |
| SR | Success Rate | 任务成功率 |
| SCS | Stage Completion Score | 阶段完成分 |

## 为什么重要

可编辑网格、正确材质、关节定义与可靠接触模型并非同一件事。资产几何与标定能够影响示范的质量；在匹配场景评估中，反而更简化的碰撞几何可能更接近柔软真实夹爪的接触表现。此工作把数据生产与评测闭环放到同一平台，适合研究 environment-ready 而非仅渲染质量。

## 核心机制

1. 3,520物体（423二级类别）及34场景；VLM选参数化建模、代码建模或表面重建，分别记录视觉、碰撞、质量和关节等属性，Blender+USD交付。
2. 单图、多图或3DGS提供场景结构约束，匹配已有资产，重建后按风格参考调材质，检查尺度/层级/依赖。
3. PICO VR模拟遥操作；或者 Agent 根据目标生成可执行任务程序，依据接触与动作日志诊断并复测，固定版本并行采样。筛掉不符合阶段、接触与最终目标的轨迹，额外示范不再逐条调用Agent。
4. 用同一公开预训练 OpenWAM-α 初始化，按任务用真实、合成或混合示范微调，再在固定底盘双臂真机评估。

```mermaid
flowchart LR
  I["图像 / 视频 / 3DGS"] --> A["部件级物体与场景资产"]
  A --> S["Isaac Sim 任务"]
  S --> P["VR 或 Agent 任务程序"]
  P --> V["轨迹验收"]
  V --> D["批量合成示范"]
  D --> W["OpenWAM 任务微调"]
  W --> R["真实机器人评估"]
```

## 评测与对比

每单位约200条示范，任务微调而不是从随机初始化纯仿真预训练。主要真机结果：

| 任务 | 200真机 | 1000仿真 | 200真机+1000仿真 |
|---|---:|---:|---:|
| 上架（60次） | 90.00% | 91.67% | 93.33% |
| 取货（120次） | 82.50% | 91.67% | 95.83% |
| 插三支笔严格顺序（60次） | 28.33% | 55.00% | 73.33% |

取货额外200真机+2000仿真 98.33%；自动生成上架示范45/60 vs 遥操43/60，相同数量，无显著性检验。插笔放宽颜色顺序混合86.67%，不可与严格73.33%混同。额外54DoF双五指手真机早餐仿真微调8/11、真实微调11/16，仅初步验证。

## 工程实践

600配对上架样本的轨迹搬运中位路径96.79→91.33cm、抓放倾角变化7.86→0.09度；成本节省64%/84%是作者估算。包装细节消融使用 ABot-Sim 0 与 TRELLIS.2 的仿真数据分别真机91.67%/80%。同一真人示范微调模型上架仿真原碰撞几何51.67%→抓取区近凸包76.67%，真机90%；可能补偿刚体/柔软表面误差，不意味着所有碰撞体都应使用凸包。

## 局限与风险

35页报告全文已核对，官方资产入口公开可浏览，未确认全量文件及单独资产许可证、训练代码与权重。网站链接的 ABot-World 0.5 代码属于另一个生成视频模型，不能当作本项目源码。无独立复现。刚体任务为主，液体与布料外观不代表已验证流体或柔体 sim-to-real；两主平台底盘全程固定，不能称移动操作已验证。

## 论文结论

合成示范可补足真实数据并在限定任务上支撑纯仿真任务微调，但数据质量、模型初始化、接触表示以及评测可靠性需要分别控制。

## 关联页面

- [ABot-World 0.5（独立视频世界模型）](./paper-abot-world-05.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)

## 参考来源

- [全文与数据核对记录](../../sources/papers/abot_sim_0_arxiv_2612_45318.md)

## 推荐继续阅读

结合机器人仿真场景生成与 OpenWAM 资料，设计固定真实样本量的仿真数据增益消融。
