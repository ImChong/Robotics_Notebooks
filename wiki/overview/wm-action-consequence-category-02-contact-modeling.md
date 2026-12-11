---
type: overview
tags: [world-models, world-action-models, category-hub, survey]
status: complete
updated: 2026-07-11
summary: "世界模型动作后果专题 · 02（4 篇）— 触觉、电流与形变如何进入状态转移？"
related:
  - ./robot-world-models-action-consequence-technology-map.md
  - ./wm-action-consequence-category-03-geometry-4d.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md
---

# 世界模型动作后果分类 02：接触状态建模

> **分类页**：对应 [具身智能研究室 · 世界模型动作后果专题](https://mp.weixin.qq.com/s/a5ZDDv70CLDfY98mfviWuA) 的 **02 接触状态建模** 段；总地图见 [动作后果技术地图](./robot-world-models-action-consequence-technology-map.md)。

## 一句话定义

**世界模型动作后果分类 02：接触状态建模**：世界模型动作后果专题 · 02（4 篇）— 触觉、电流与形变如何进入状态转移？

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 联合未来观测与动作生成的具身策略 |
| VLA | Vision-Language-Action | 常被修正、筛选或后训练的上层策略 |
| WM | World Model | 预测动作后果的潜变量或视频模型 |
| MoE | Mixture of Experts | 异构动作模态的专家混合架构 |

## 本组工作

| 工作 | Wiki 实体 | 文内角色 |
|------|-----------|----------|
| VT-WAM | [../entities/paper-vt-wam-visuotactile-contact-rich](../entities/paper-vt-wam-visuotactile-contact-rich.md) | 视觉-触觉形变与动作联合流匹配 + 接触门控注意力 |
| TACO | [../entities/paper-taco-tactile-wm-vla-posttrain](../entities/paper-taco-tactile-wm-vla-posttrain.md) | 识别-想象-标注闭环，把失败片段转为 VLA 后训练数据 |
| Current as Touch | [../entities/paper-current-as-touch-proprioceptive-contact](../entities/paper-current-as-touch-proprioceptive-contact.md) | 电机电流/关节状态预测柔顺参考位置 |
| Deform360 | [../entities/paper-deform360-deformable-visuotactile-dataset](../entities/paper-deform360-deformable-visuotactile-dataset.md) | 198 类可变形物体大规模视触觉数据集 |

## 架构与路线图

```mermaid
flowchart LR
    Data["数据底座: Deform360 (198 类可变形物体视触觉数据)"] --> Policy["接触状态进入状态转移与策略"]
    Policy --> M1["VT-WAM: 视触觉形变与动作联合流匹配 + 接触门控"]
    Policy --> M2["TACO: 识别-想象-标注闭环 -> 失败片段转 VLA 后训练"]
    Policy --> M3["Current as Touch: 电机电流/关节状态预测柔顺参考位置"]
```

## 为什么重要

- 为世界模型动作后果分类 02：接触状态建模研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

世界模型动作后果专题 · 02（4 篇）— 触觉、电流与形变如何进入状态转移？

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [World Action Models](../concepts/world-action-models.md)
- [动作后果技术地图](./robot-world-models-action-consequence-technology-map.md)

## 参考来源

- [wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md](../../sources/blogs/wechat_embodied_ai_lab_robot_world_models_action_consequence_2026.md)

## 推荐继续阅读

- [robot-world-models-action-consequence-technology-map](./robot-world-models-action-consequence-technology-map.md)
- [wm-action-consequence-category-03-geometry-4d](./wm-action-consequence-category-03-geometry-4d.md)
