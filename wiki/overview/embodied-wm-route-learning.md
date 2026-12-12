---
type: overview
tags: [world-models, category-hub, survey, embodied-wm-six-routes]
status: complete
updated: 2026-12-12
summary: "具身世界模型六路线 · 学习主导型 — 训练时在想象经验中优化另一套策略。"
related:
  - ./embodied-wm-six-routes-technology-map.md
  - ../methods/generative-world-models.md
original: ../../sources/blogs/rank500-g-432.md
sources:
  - ../../sources/blogs/rank500-g-432.md
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
---

# 具身世界模型六路线 · 学习主导型

> **分类页**：对应 [六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 的 **学习主导型** 段；总地图见 [embodied-wm-six-routes-technology-map](./embodied-wm-six-routes-technology-map.md)。

## 一句话定义

**具身世界模型六路线 · 学习主导型**：具身世界模型六路线 · 学习主导型 — 训练时在想象经验中优化另一套策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 预测未来状态/观测的内部模型 |
| WAM | World Action Model | 联合未来与动作的具身策略 |
| MPC | Model Predictive Control | 模型内滚动搜索动作 |

## 本组工作

| 工作 | Wiki 实体 | 文内角色 |
|------|-----------|----------|
| World Models (Ha & Schmidhuber) | [paper-ha-schmidhuber-world-models](../entities/paper-ha-schmidhuber-world-models.md) | VAE+MDN-RNN 梦境中训练小控制器。 |
| Dreamer | [paper-dreamer-latent-imagination](../entities/paper-dreamer-latent-imagination.md) | 潜在想象轨迹上训练 actor-critic。 |
| DreamerV3 | [paper-shenlan-wm-13-dreamerv3](../entities/paper-shenlan-wm-13-dreamerv3.md) | 单套算法配置覆盖更丰富任务族的在线想象 RL。 |
| RISE | [paper-sa-2602-11075-rise-self-improving-robot-policy-with-compositio](../entities/paper-sa-2602-11075-rise-self-improving-robot-policy-with-compositio.md) | 独立 VLA 在多视角想象环境中生成轨迹并持续更新。 |
| World4RL | [paper-sa-2509-19080-world4rl-diffusion-world-models-for-policy-refin](../entities/paper-sa-2509-19080-world4rl-diffusion-world-models-for-policy-refin.md) | 扩散式操作策略的世界模型后训练。 |
| Robotic World Model | [robotic-world-model-eth-rsl](../entities/robotic-world-model-eth-rsl.md) | 腿足与人形控制上的机器人世界模型想象学习。 |
| DreamGen | [paper-notebook-dreamgen-unlocking-generalization-in-robot-learn](../entities/paper-notebook-dreamgen-unlocking-generalization-in-robot-learn.md) | 生成新任务场景机器人视频并补充动作信息训练下游策略。 |
| DayDreamer | [paper-daydreamer-world-models-real-robots](../entities/paper-daydreamer-world-models-real-robots.md) | 世界模型直接在真实机器人上训练策略，无需仿真。 |
| UniSim | [paper-unisim](../entities/paper-unisim.md) | 生成式世界模型作可交互神经环境训练策略。 |
| GigaWorld-0 | [gigaworld-0](../entities/gigaworld-0.md) | 视频外观/动作建模连接 3DGS 与规划，服务 VLA 数据生成。 |
| GR00T-Dreams | [paper-gr00t-dreams-synthetic-trajectories](../entities/paper-gr00t-dreams-synthetic-trajectories.md) | 世界模型扩展机器人轨迹作合成数据。 |

## 架构与路线图

```mermaid
flowchart TD
    Core["学习主导型 WM (在想象经验中优化外部策略)"]
    LatentRL["潜在想象 RL 与真机学习"]
    GenEnv["生成式神经环境与合成轨迹"]
    PolicyRef["面向 VLA / 操作 / 腿足的策略更新"]

    Core --> LatentRL
    Core --> GenEnv
    Core --> PolicyRef

    LatentRL --> L1["World Models (VAE+MDN-RNN) · Dreamer · DreamerV3 · DayDreamer (真机直训)"]
    GenEnv --> G1["UniSim (交互神经环境) · DreamGen · GR00T-Dreams (合成轨迹) · GigaWorld-0"]
    PolicyRef --> P1["RISE (VLA 想象自改进) · World4RL (扩散操作后训练) · Robotic World Model (腿足/人形)"]
```

## 为什么重要

- 为具身世界模型六路线 · 学习主导型研究与工程实践提供明确的方法基线、系统边界与可复现参考。
- 与知识库中相关控制、表征及评测体系交叉印证，便于横向比较优劣与适用前提。

## 核心机制

具身世界模型六路线 · 学习主导型 — 训练时在想象经验中优化另一套策略。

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

- [一手原文核对](../../sources/blogs/rank500-g-432.md)。学习主导型利用世界模型生成训练信号或交互轨迹，关注所得策略的学习效果；这不是把规划时的每次在线推演视为同一用法。 分类描述世界模型在系统内的角色，不保证在所有任务中优于在线规划，指标需回到论文协议。

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)

## 推荐继续阅读

- [embodied-wm-six-routes-technology-map](./embodied-wm-six-routes-technology-map.md)
- [generative-world-models](../methods/generative-world-models.md)
