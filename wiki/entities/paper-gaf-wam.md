---
type: entity
project_id: gaf-wam
arxiv: "2612.28387"
project: https://chaiying1.github.io/projects/GAF-WAM/
status: complete
updated: 2026-12-21
tags: [paper, robotics, manipulation, world-models]
summary: "让动作专家直接读取几何，将感知或目标表示转为可执行的闭环控制计划。"
original: ../../sources/papers/gaf-wam-arxiv-2612-28387.md
sources:
  - ../../sources/papers/gaf-wam-arxiv-2612-28387.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-visual-perception.md
---

# GAF-WAM：让动作专家直接读取几何 / Geometry-Aligned Features for Direct Geometric Conditioning within the Action Expert in World Action Models

## 一句话定义

当前 RGB 用冻结 VGGT 得到几何 token，未来视频特征经 Geometry Adapter 转成预测几何 token。动作专家以并行交叉注意力读取当前与未来几何，不必先把特征解码成深度图。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 将感知和任务条件转为动作 |
| WAM | World Action Model | 将未来预测与动作建模关联 |
| RGB | Red Green Blue | 相机的彩色帧输入 |

## 为什么重要

接口选错时，增加推理预算未必能改善控制。当前 RGB 用冻结 VGGT 得到几何 token，未来视频特征经 Geometry Adapter 转成预测几何 token。动作专家以并行交叉注意力读取当前与未来几何，不必先把特征解码成深度图。

## 核心机制

先用未来帧的 VGGT 对齐适配器，再在视频和动作联合训练中放开适配器，让动作监督塑造特征；继续保持对齐并不一定更好。

```mermaid
flowchart LR
  A["RGB 到冻结 VGGT"] --> B["预测视频到几何适配器"]
  B --> C["并行注意力到动作专家"]
  C --> D["执行动作并读新观测"]
  D --> A
```

## 评测与对比

LIBERO 99.15%、RoboTwin 2.0 92.37% 均为仿真成功率。真机另有双臂试验，部分完成分不能当作完整成功率。

## 工程实践

先分别记录观测更新、模型决策和命令发送的时间戳，再测试短动作块闭环与长时程成功率；不要用单个模型计时替代整机延迟。区分冻结 VGGT 当前特征、预测未来几何与用于分析的深度可视化。补充中的线性读出只说明可解码性，不是策略执行链；多层几何对齐未改善闭环结果。

## 局限与风险

区分冻结 VGGT 当前特征、预测未来几何与用于分析的深度可视化。补充中的线性读出只说明可解码性，不是策略执行链；多层几何对齐未改善闭环结果。 核对时未验证公开可运行实现和配套权重，不把论文或项目演示当作复现。

## 关联页面

- [世界模型](../methods/generative-world-models.md)：区分未来信息与实际执行的动作。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：分清视觉输出、任务坐标和控制输入。

## 参考来源

- [作者论文与补充材料](https://arxiv.org/html/2612.28387v1)
- [一手资料核对笔记](../../sources/papers/gaf-wam-arxiv-2612-28387.md)

## 推荐继续阅读

- [世界模型建模与评测](../methods/generative-world-models.md)

## 结论

LIBERO 99.15%、RoboTwin 2.0 92.37% 均为仿真成功率。真机另有双臂试验，部分完成分不能当作完整成功率。
