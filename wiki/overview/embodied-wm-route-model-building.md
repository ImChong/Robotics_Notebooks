---
type: overview
tags: [world-models, category-hub, survey, embodied-wm-six-routes]
status: complete
updated: 2026-12-12
summary: "具身世界模型六路线 · 模型构建型 — 学习并验证世界预测器本身；输出侧重预测精度、物理一致性与 rollout。"
related:
  - ./embodied-wm-six-routes-technology-map.md
  - ../methods/generative-world-models.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
---

# 具身世界模型六路线 · 模型构建型

> **分类页**：对应 [六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 的 **模型构建型** 段；总地图见 [embodied-wm-six-routes-technology-map](./embodied-wm-six-routes-technology-map.md)。

## 一句话定义

**具身世界模型六路线 · 模型构建型**：具身世界模型六路线 · 模型构建型 — 学习并验证世界预测器本身；输出侧重预测精度、物理一致性与 rollout。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 预测未来状态/观测的内部模型 |
| WAM | World Action Model | 联合未来与动作的具身策略 |
| MPC | Model Predictive Control | 模型内滚动搜索动作 |

## 本组工作

| 工作 | Wiki 实体 | 文内角色 |
|------|-----------|----------|
| ContactNets | [paper-contactnets-contact-dynamics](../entities/paper-contactnets-contact-dynamics.md) | 结构化状态空间学习接触几何与物理约束的动力学；以预测精度与穿透检验为终点。 |
| GAIA-1 | [paper-gaia1](../entities/paper-gaia1.md) | 驾驶视频+文本+自车动作统一编码的动作条件视觉未来生成。 |
| Cosmos Predict | [paper-sa-2501-03575-cosmos-world-foundation-model-platform-for-physi](../entities/paper-sa-2501-03575-cosmos-world-foundation-model-platform-for-physi.md) | NVIDIA 从大规模视频与 Physical AI 数据学习时空先验，可后训练到机器人/自动驾驶。 |
| Qwen-RobotWorld | [paper-sa-2606-17030-qwen-robotworld-unifying-embodied-world-modeling](../entities/qwen-robot-world.md) | 自然语言作统一动作接口，跨操作/驾驶/导航与人到机器人迁移预测视觉未来。 |
| Genie | [paper-sa-2402-15391-genie-generative-interactive-environments](../entities/paper-sa-2402-15391-genie-generative-interactive-environments.md) | 从无动作标签视频发现可交互潜在控制的可探索环境。 |
| Matrix-Game 3.5 | [paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact](../entities/paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact.md) | 720p 实时流式交互世界与分钟级场景记忆；策展口径对应 Matrix-Game 3.x 线。 |

## 架构与路线图

```mermaid
flowchart LR
    Core["模型构建型 WM (预测器精度、物理一致性与 rollout)"]
    Dyn["接触与物理动力学建模"]
    CondGen["动作 / 语言条件时空生成"]
    LatentStream["无动作发现与实时流式交互"]

    Core --> Dyn
    Core --> CondGen
    Core --> LatentStream

    Dyn --> D1["ContactNets: 结构化状态空间接触几何与约束"]
    CondGen --> C1["GAIA-1: 视频+文本+自车动作生成"]
    CondGen --> C2["Cosmos Predict: 大规模 Physical AI 时空先验"]
    CondGen --> C3["Qwen-RobotWorld: 自然语言统一动作接口"]
    LatentStream --> L1["Genie: 无动作标签发现可交互潜在控制"]
    LatentStream --> L2["Matrix-Game 3.5: 720p 流式交互与分钟级记忆"]
```

## 为什么重要

- 为具身世界模型六路线 · 模型构建型研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

具身世界模型六路线 · 模型构建型 — 学习并验证世界预测器本身；输出侧重预测精度、物理一致性与 rollout。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [六路线技术地图](./embodied-wm-six-routes-technology-map.md)
- [Generative World Models](../methods/generative-world-models.md)

## 参考来源

- [原文核对](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- 原刊模型构建型一节按结构化动力学、动作条件视频、世界先验串起代表类别；Matrix-Game 3.5 的相机条件可交互不等于机器人动作闭环。

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)

## 推荐继续阅读

- [embodied-wm-six-routes-technology-map](./embodied-wm-six-routes-technology-map.md)
- [generative-world-models](../methods/generative-world-models.md)
