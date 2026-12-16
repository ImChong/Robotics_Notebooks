---
type: entity
project_id: scalemore
arxiv: "2612.22658"
project: https://vlar-group.github.io/ScaleMore.html
tags: [paper, manipulation]
status: complete
updated: 2026-12-16
original:
  - ../../sources/papers/scalemore-arxiv-2612-22658.md
sources:
  - ../../sources/papers/scalemore-arxiv-2612-22658.md
related:
  - ../concepts/world-action-models.md
  - ../tasks/manipulation.md
summary: "运动表征不绑定某个本体的关节空间，也不先对齐不同机器人。后训练让运动专家与动作专家互相提供条件，预测的是物体运动而不是整张未来画面。"
---

# 用物体运动表征预训练机器人操作 | ScaleMore: Scaling Object Motion Representations for Robotic Manipulation

## 一句话定义

运动表征不绑定某个本体的关节空间，也不先对齐不同机器人。

## 英文缩写速查

- **OOD**（Out of Distribution）：训练分布之外。

## 为什么重要

降低像素重建负担，让变化中的对象成为动作模型直接预测的对象。

## 核心机制

运动表征不绑定某个本体的关节空间，也不先对齐不同机器人。后训练让运动专家与动作专家互相提供条件，预测的是物体运动而不是整张未来画面。

```mermaid
flowchart LR
    A["无标注跨来源视频"] --> B
    B["提取物体三维时空运动"] --> C
    C["训练运动 tokenizer 和运动专家"] --> D
    D["双向注意力联合后训练动作"]
```

## 实验与评测

表 4 四项真机平均 62.50%，π0.5 45.83%，μ0 11.46%；其中插花 37.50%，不能用抓放 75% 代表所有任务。附录表 21 的 210.8 ms 指 A800 上 2.8B 配置生成 50 步动作块，不是传感到执行时延。

## 与其他工作对比

对比像素生成式 WAM 时应分别控制数据量与后训练。作者报告的运动预测扩展规律不等于任意任务成功率按同一曲线增长；未确认公开实现。

## 工程实践

单独记录每个动作块的推理时延、实际执行步数与任务成功。

## 局限

不同预训练数据与后训练配置的结果不能混成一个泛化收益；本次没有验证公开实现。

## 结论

运动表征不绑定某个本体的关节空间，也不先对齐不同机器人。

## 推荐继续阅读

复查§3、表 4、附录表 19–22。区分数据、算法、评测协议和可复现材料，不将作者数字视为本地实测。

## 关联页面

- [模仿学习：核对示范和执行条件](../methods/imitation-learning.md)

- [方法入口](../concepts/world-action-models.md)
- [应用与验证](../tasks/manipulation.md)

## 参考来源

- [一手原文](https://arxiv.org/html/2612.22658v1) · [作者项目页](https://vlar-group.github.io/ScaleMore.html)
- [核查归档](../../sources/papers/scalemore-arxiv-2612-22658.md)
