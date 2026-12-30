---
type: entity
project_id: manyworlds
arxiv: "2612.43752"
project: https://suchenl.github.io/ManyWorlds/
code: https://github.com/Suchenl/ManyWorlds
dataset: https://huggingface.co/datasets/Suchenl/ManyWorlds-81K
tags: [paper, world-model, video-action, data-augmentation, verifier, robot-learning]
status: complete
updated: 2026-12-30
summary: "保持原始动作标签不变，用冻结视频模型重渲染场景并以八类检查筛选；80,894个pair、625同池变体29.2%→38.3% RoboTwin，真实FR3视觉扰动35.6%→45%。"
original: ../../sources/papers/manyworlds_arxiv_2612_43752.md
sources:
  - ../../sources/papers/manyworlds_arxiv_2612_43752.md
related:
  - ./robotwin.md
  - ../methods/generative-data-augmentation.md
  - ../methods/robot-learning-data-pipelines.md
---

# ManyWorlds：同一轨迹的视频重渲染与动作兼容性筛选

[论文](https://arxiv.org/abs/2612.43752) · [项目页](https://suchenl.github.io/ManyWorlds/) · [代码](https://github.com/Suchenl/ManyWorlds) · [数据](https://huggingface.co/datasets/Suchenl/ManyWorlds-81K)

## 一句话定义

用冻结的视频生成器修改原机器人录像的外观，同时沿用原始动作；通过原视频对照验证变化实现且动作标签仍然成立，淘汰错误生成。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| PCK | Percentage of Correct Keypoints | 关键点误差阈内比例 |
| ECC | Enhanced Correlation Coefficient | 图像配准 |
| FK | Forward Kinematics | 正运动学 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

光照、背景变换可能不需要重新采集轨迹，但生成视频可能让物体提前被抓起。视觉逼真不等于动作标注正确；对同源视频进行质量筛选可能比无约束增加样本更有用。

## 核心机制

1. Evidence Extractor：原始RGB、状态、动作、帧索引、可见性，提取机器人和物体的mask/keypoints/track及可用接触状态。
2. Proposer：五类外观加物体编辑，每类三个强度，保持交互与相机；只描述可见机器人部件。
3. Generator：冻结 H3-turbo 4步，RGB+文本→视频，原始动作绕过生成器；依据保存的source frame index配对。不是动作条件预测或新轨迹合成。
4. Verifier：相机、运动、物体、幽灵部件、提前任务完成、时间warp、曝光、编辑完成度共八类检查，全部适用项通过方可收录；缺失证据记录，必要分数缺失阻断；有限重试。

```mermaid
flowchart LR
  V["源视频"] --> E["证据提取"]
  E --> P["编辑提议"]
  P --> G["冻结视频生成器"]
  V --> G
  G --> Q["与源视频和请求对照"]
  E --> Q
  Q -->|通过| R["生成视频与原动作"]
  Q -->|拒绝| X["有限重试或丢弃"]
  A["原始动作与索引"] --> R
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant P as Production pipeline
  participant G as Generator
  participant V as Verifier
  participant R as release.gate.evaluate
  P->>G: source RGB and edit
  G-->>P: rendered candidate
  P->>V: source relative scores
  V->>R: explicit v11 and require_edit
  R-->>P: accepted / rejected / unscored
  P->>P: accepted pair + frame index
```

## 评测与对比

| 实验条件 | 作者报告 |
|---|---:|
| 人工抽样动作不兼容 | 23.9%→3.3% |
| 四任务六设置，随机 vs 筛选 | 1052/3600→1380/3600 |
| 加强2D增广 | 1185/3600 |
| FR3三视觉偏移随机 vs 筛选 | 35.6%→45.0% |

同池1104首试、每组加入625额外片（共享400），每源配额相同、三随机训练种子，同测试组。比随机优22/24任务条件；比加强2D仅15/24，去掉Bell总差−0.8pp；相机高度/位置变化不一定获益。新动作域随机化不同于固定动作的外观编辑。真机两任务三策略60次/格，仅外视角重渲染（腕视角2/410通过）。不等于跨机器人实测。

## 工程实践

数据80,894 pairs/6,413 distinct源/25本体，HF总行数87,307为pairs和sources相加。四核心证据全的63,512、strict20,990，严格过滤损失覆盖。使用源索引提取动作时勿按生成视频长度再缩放时间。显式 v11、require_edit=True、require_view=True，检查缺失字段和skip。150 AST、7原生gate fixture、作者统计脚本复算成功；未运行GPU模型或训练。数据约461.67 GB，按域许可不同，AgiBot/Galaxea/RealSource为CC BY-NC-SA，不能据代码Apache许可商用。

## 局限与风险

置信度来自可视证据而非精确物理真值：407可跟踪接受片中约28%偏至少2源帧，手指时序诊断不参与发布规则，接触时机仍不可可靠确定。按源分组划分训练测试避免同轨迹变体泄漏。未发布原视频、拒绝候选、完整审计细目；生产检验算力与生成近似，论文不是等总成本比较。

## 论文结论

可保持原动作的生成变体能增强特定视觉泛化，但质量与目标分布比视觉真实感或数量本身重要，不能替代新动作数据、物理仿真与真机验证。

## 关联页面

- [RoboTwin](./robotwin.md)
- [生成式数据增强](../methods/generative-data-augmentation.md)
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [论文全文与源码数据核验](../../sources/papers/manyworlds_arxiv_2612_43752.md)

## 推荐继续阅读

在一致的原轨迹配额下比较随机与筛选、加强二维增强，报告任务级结果和观测-动作时间偏差。
