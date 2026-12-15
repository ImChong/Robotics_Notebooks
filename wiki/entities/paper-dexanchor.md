---
type: entity
project_id: dexanchor
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.18819"
summary: "从单目视频重建身手动作，把身体部位之间的接近和接触重定向，而不只追踪孤立关键点。"
project: https://leggedrobotics.github.io/dexanchor/
sources:
  - ../../sources/papers/dexanchor-arxiv-2612-18819.md
original:
  - ../../sources/papers/dexanchor-arxiv-2612-18819.md
related:
  - ../concepts/motion-retargeting.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
---

# DexAnchor：保持身体关系的灵巧人形重定向 | DexAnchor: Relation-Space Retargeting for Body-Referenced Geometry on Dexterous Humanoids

## 一句话定义

从单目视频重建身手动作，把身体部位之间的接近和接触重定向，而不只追踪孤立关键点。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DGS | Deutsche Gebärdensprache | 德语手语评测片段 |

## 为什么重要

逐关键点缩放可能把代表语义的手部接触改成悬空，而整段优化可同时约束接触与可达性。

## 核心原理

把人体语义表面锚点移到机器人表面，为近距离接触保留相对几何、为较远距离按可达性缩放；用稀疏整段优化约束关节限位、自碰撞与平滑。

```mermaid
flowchart LR
  A["单目视频身手重建"] --> B
  B["从人体映射表面锚点"] --> C
  C["保持接触关系的整段优化"] --> D
  D["输出人形运动参考"]
```

## 评测与证据

400 段 DGS 片段复现 77% 源邻近事件，OmniRetarget 为 50%；173 段 BEAT2 为 62% 对 23%。另有真人视频到人形实机演示。

## 与其他工作对比

分别测接触位置、残余距离和全身误差；手到下巴与手到胸口不能用相同的全身均方误差替代。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

本次为论文核对，未验证可运行实现。

## 局限与风险

接触复现比例是几何评测，不是手语可懂度或真机成功率。

## 结论

动作越依赖身体部位之间的关系，越有必要把这些关系直接写入重定向目标。

## 关联页面

- [动作重定向](../concepts/motion-retargeting.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [人形机器人运动](../tasks/humanoid-locomotion.md)

## 参考来源

- [一手资料归档](../../sources/papers/dexanchor-arxiv-2612-18819.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.18819v1)
- [作者项目页](https://leggedrobotics.github.io/dexanchor/)
