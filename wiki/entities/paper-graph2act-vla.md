---
type: entity
project_id: graph2act-vla
arxiv: "2612.28606"
status: complete
updated: 2026-12-21
tags: [paper, robotics, manipulation, world-models]
summary: "用物体关系图描述阶段目标，将感知或目标表示转为可执行的闭环控制计划。"
original: ../../sources/papers/graph2act-vla-arxiv-2612-28606.md
sources:
  - ../../sources/papers/graph2act-vla-arxiv-2612-28606.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-visual-perception.md
---

# Graph2Act-VLA：用物体关系图描述阶段目标 / Enhancing Long-Horizon Manipulation with Object-Centric Graph Representations of Stage Goals

## 一句话定义

把每阶段的目标写成物体状态图：节点描述实体存在与目标参考位置，边表示相对位置关系。策略由当前图像、机器人状态和指令预测图条件及语义子任务。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 将感知和任务条件转为动作 |
| WAM | World Action Model | 将未来预测与动作建模关联 |
| RGB | Red Green Blue | 相机的彩色帧输入 |

## 为什么重要

接口选错时，增加推理预算未必能改善控制。把每阶段的目标写成物体状态图：节点描述实体存在与目标参考位置，边表示相对位置关系。策略由当前图像、机器人状态和指令预测图条件及语义子任务。

## 核心机制

动作专家让粗路点流与精细动作流同一流时间联合生成，最终只执行动作流。部署每次重算条件，不需要标注图编码器、几何解码器或阶段终点图像。

```mermaid
flowchart LR
  A["图像状态与语言"] --> B["预测实体位置和关系图"]
  B --> C["粗路点与细动作同步生成"]
  C --> D["执行动作并读新观测"]
  D --> A
```

## 评测与对比

7 项仿真平均 62.4%，4 项长时程真机平均 73.5%；相对各自最强对照分别提高 9.7 与 22.5 个百分点，任务集不同。

## 工程实践

先分别记录观测更新、模型决策和命令发送的时间戳，再测试短动作块闭环与长时程成功率；不要用单个模型计时替代整机延迟。训练用 Qwen 辅助划分阶段，参考坐标来自记录或仿真状态；不是 Qwen 从图像直接提供真值 3D。双臂路点在各自基座坐标系中表达；有限槽位对过多物体有取舍。

## 局限与风险

训练用 Qwen 辅助划分阶段，参考坐标来自记录或仿真状态；不是 Qwen 从图像直接提供真值 3D。双臂路点在各自基座坐标系中表达；有限槽位对过多物体有取舍。 核对时未验证公开可运行实现和配套权重，不把论文或项目演示当作复现。

## 关联页面

- [世界模型](../methods/generative-world-models.md)：区分未来信息与实际执行的动作。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：分清视觉输出、任务坐标和控制输入。

## 参考来源

- [作者论文与补充材料](https://arxiv.org/html/2612.28606v1)
- [一手资料核对笔记](../../sources/papers/graph2act-vla-arxiv-2612-28606.md)

## 推荐继续阅读

- [世界模型建模与评测](../methods/generative-world-models.md)

## 结论

7 项仿真平均 62.4%，4 项长时程真机平均 73.5%；相对各自最强对照分别提高 9.7 与 22.5 个百分点，任务集不同。
