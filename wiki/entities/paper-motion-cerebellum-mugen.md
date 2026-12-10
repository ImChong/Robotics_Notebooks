---
type: entity
tags: [paper, motion-cerebellum-survey, humanoid, motion-control, pku]
status: complete
updated: 2026-12-10
arxiv: "2605.24592"
summary: "可提示小脑：多技能生成式运动控制。输入是多技能运动数据和任务条件；实现上用 VQ-VAE 离散化运动技能，再结合模型式 RL 和师生蒸馏训练统一控制器；目标是让多个 locomotion 技能共享一个生成式动作空间。"
original: ../../sources/papers/motion_cerebellum_survey_39_mugen.md
sources:
  - ../../sources/papers/motion_cerebellum_survey_39_mugen.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-05-promptable-control.md
---

# MuGen

**MuGen** 收录于 [具身智能研究室 · 运动小脑 64 篇长文](https://mp.weixin.qq.com/s/Kx9myecE1Z0eGqOapoqQnA) **第 39/64** 篇，归类为 **E 可提示控制**。

## 一句话定义

可提示小脑：多技能生成式运动控制。输入是多技能运动数据和任务条件；实现上用 VQ-VAE 离散化运动技能，再结合模型式 RL 和师生蒸馏训练统一控制器；目标是让多个 locomotion 技能共享一个生成式动作空间。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| RL | Reinforcement Learning | 通过与环境交互学习策略的范式 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |

## 为什么重要

- 可提示小脑：多技能生成式运动控制。输入是多技能运动数据和任务条件；实现上用 VQ-VAE 离散化运动技能，再结合模型式 RL 和师生蒸馏训练统一控制器；目标是让多个 locomotion 技能共享一个生成式动作空间。
- 运动小脑 64 篇 **#39/64** · 可提示小脑：多技能生成式运动控制。

## 流程总览

```mermaid
flowchart TD
    DS["人体运动数据集<br/>(重定向 LaFAN1 运动子集)"] --> TE["Teacher 编码器 E<br/>输入特权观测 s + 参考动作 m, 得连续嵌入 z"]
    TE --> VQ["VQ 瓶颈: 量化到最近码本项<br/>共享 VQ Codebook B"]
    VQ --> TD["Teacher 解码器 D<br/>由码 + 当前状态输出关节目标 a"]
    TD --> PD["PD 控制 / 仿真环境"]
    TD --> WM["世界模型 W<br/>预测下一状态, 供反向传播"]
    WM -. "可微预测, 反传梯度" .-> TE
    SE["Student 编码器<br/>输入受限观测 + 受限目标<br/>L_align 对齐 Teacher 嵌入"] --> VQ2["经冻结的共享码本 B 量化"]
    VQ -. "共享码本" .-> VQ2
    VQ2 --> SD["Student 解码器<br/>从受限观测解码动作"]
    TD -. "L_BC 动作级行为克隆" .-> SD
    SD --> DEP["可部署 Student 策略<br/>(蒸馏阶段逐步接管控制)"]
    subgraph SCH["三阶段训练"]
        S1["1 Pretraining<br/>仅训练 Teacher + 世界模型, 建立码本"] --> S2["2 Warming up<br/>全部模块训练, 仍由 Teacher 采样"]
        S2 --> S3["3 Distillation<br/>冻结 Teacher 与码本, Teacher 选用概率线性退火至零"]
    end
```

图依据：论文 §III.B–§III.E / Fig.2（训练期世界模型与 Teacher 的交替更新按 §III.B 文字概括）

## 核心机制（归纳）

### 1）策展导读要点

可提示小脑：多技能生成式运动控制。输入是多技能运动数据和任务条件；实现上用 VQ-VAE 离散化运动技能，再结合模型式 RL 和师生蒸馏训练统一控制器；目标是让多个 locomotion 技能共享一个生成式动作空间。

### 2）策展导读要点

机构：北京大学

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 39/64 |
| 分组 | E 可提示控制 |
| 机构 | 北京大学 |
| 论文/项目 | https://arxiv.org/abs/2605.24592v1 |

## 结论

**MuGen 的取舍是把「多技能」的复杂度搬进一个离散化的生成式动作空间，让一个统一控制器承接多种 locomotion 技能，而不是给每个技能各训一套策略。**

- 真正起作用的机制是 **VQ-VAE 把运动技能离散化** 成可复用的动作词表，再由模型式 RL 与师生蒸馏把这套动作空间落成一个可执行的统一控制器；「可提示」是共享动作空间的结果，不是额外挂上去的接口。
- 定位在 **E 可提示控制**（运动小脑 64 篇 #39/64，北京大学），解决的是身体层「一套控制器覆盖多技能」的问题。
- 适用边界：输入端依赖多技能运动数据与任务条件，技能覆盖面因此受数据边界约束；它仍属身体层方案，不替代 VLA / 世界模型的任务规划。
- 本页是策展编译的清单索引归纳，**量化 benchmark、消融与实机指标均未在本页给出**，选型前需回到 [参考来源](#参考来源) 的原文 / 项目页核对。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)、[motion-cerebellum-category-05-promptable-control](../overview/motion-cerebellum-category-05-promptable-control.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 运动小脑条目解决 **身体层** 问题，不替代 VLA/世界模型的任务规划。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [腿足运动控制](../tasks/locomotion.md) — 延伸阅读，对照腿足移动任务。

## 关联页面

- 技术地图：[humanoid-motion-cerebellum-technology-map.md](../overview/humanoid-motion-cerebellum-technology-map.md)
- 分类 hub：[motion-cerebellum-category-05-promptable-control.md](../overview/motion-cerebellum-category-05-promptable-control.md)

## 参考来源

- [motion_cerebellum_survey_39_mugen.md](../../sources/papers/motion_cerebellum_survey_39_mugen.md)
- [motion_cerebellum_64_catalog.md](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)
- [arXiv PDF](https://arxiv.org/pdf/2605.24592)：已通读方法部分（实验与附录以略读为准）：Abstract、I. Introduction、III. Method（A–E）；IV 实验略读

## 推荐继续阅读

- [运动小脑技术地图](../overview/humanoid-motion-cerebellum-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
