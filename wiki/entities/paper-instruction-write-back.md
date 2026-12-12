---
type: entity
project_id: instruction-write-back
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.14234"
project: https://vanlinlin.github.io/instruction-writeback/
original:
  - ../../sources/papers/instruction-write-back.md
sources:
  - ../../sources/papers/instruction-write-back.md
  - ../../sources/sites/instruction-write-back.md
related:
  - ../methods/behavior-cloning.md
  - ../tasks/manipulation.md
summary: "闭环中任务先验可能压过语言指令；在适用架构的图像注意力键值中增强指令信号。"
---

# 冻结 VLA 的免训练指令回写 / Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back

## 一句话定义

闭环中任务先验可能压过语言指令；在适用架构的图像注意力键值中增强指令信号。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| KV | Key/Value | 注意力中用于检索和传递信息的键和值 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 纽约州立大学奥尔巴尼分校、国立阳明交通大学 |
| 作者或维护者 | Yu-Fan Lin、Chih-Chung Hsu、Xin Li、Ming-Ching Chang |

闭环中任务先验可能压过语言指令；在适用架构的图像注意力键值中增强指令信号。

## 核心原理

比较目标指令与中性提示得到视觉 KV 的差分，再按固定尺度回写给冻结的动作专家。论文区分图像 KV 带指令信号的架构与信号主要留在文本内的架构，后者不能套用同样结论。

```mermaid
flowchart LR
  S0["固定观测，构造指令和中性提示"] --> S1
  S1["对比图像 KV 得到条件差分"] --> S2
  S2["向动作专家回写并生成动作块"] --> S3
  S3["持续复测闭环与原任务退化"]
```

## 评测与证据

指定杯子留出起点的成功率从 61/120（50.8%）到 113/120（94.2%）；LIBERO-CF 三套平均 11.4% 到 22.8%，但原版 LIBERO 损失 4.05 个百分点。随机同范数方向未带来同样效果。

## 与其他工作的对比

- **对比权重微调方法**：无需更新模型权重即可在推理时增强冻结动作专家对语言指令的响应，但每次调用需额外构造中性提示以计算视觉 KV 差分。
- **对比随机同范数扰动与跨架构迁移**：随机同范数方向无法复现该提升；且论文明确区分图像 KV 含指令信号的架构与指令信号留在文本内的架构，后者不能套用同款干预。

## 结论

在图像 KV 携带指令信号的冻结 VLA 架构中，通过目标指令与中性提示的视觉 KV 差分回写，可以低侵入地缓解闭环先验压制指令的问题，但伴随原任务回归风险。

- 干预前必须先核查目标 VLA 的注意力结构是否将指令信号写入图像 KV，不能跨架构盲用。
- 评估时需同时记录反事实/留出场景收益（如 LIBERO-CF 11.4%→22.8%）与原基准退化（原版 LIBERO -4.05 个百分点）。
- 若闭环对延迟敏感，需将构造中性提示的额外推理开销纳入实测预算。

## 工程实践

没有更新模型权重，但每次调用需要目标与中性提示对应的条件；需将额外计算、正常任务回归、首动作和闭环结局分别记录。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.14234 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险

结果来自 LIBERO 仿真，中性提示有人工/规则准备，效果不能外推至真机或不兼容的注意力架构。

## 关联页面

- [方法入口：behavior-cloning](../methods/behavior-cloning.md)
- [交叉阅读：manipulation](../tasks/manipulation.md)

## 参考来源

- [论文原文归档](../../sources/papers/instruction-write-back.md)
- [官方项目入口](../../sources/sites/instruction-write-back.md)

## 推荐继续阅读

- [Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back（arXiv HTML）](https://arxiv.org/html/2612.14234v1)
