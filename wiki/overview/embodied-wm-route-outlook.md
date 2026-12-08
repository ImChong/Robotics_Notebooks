---
type: overview
tags: [world-models, category-hub, survey, embodied-wm-six-routes]
status: complete
updated: 2026-12-08
summary: "具身世界模型六路线 · 趋势与判断 — 文内五个判断与行业方向所引工作。"
related:
  - ./embodied-wm-six-routes-technology-map.md
  - ../methods/generative-world-models.md
original:
  - ../../sources/sites/embodied-wm-route-outlook-primary-audit-20261208.md
sources:
  - ../../sources/sites/embodied-wm-route-outlook-primary-audit-20261208.md
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
---

# 具身世界模型六路线 · 趋势与判断

> **分类页**：对应 [六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 的 **趋势与判断** 段；总地图见 [embodied-wm-six-routes-technology-map](./embodied-wm-six-routes-technology-map.md)。

## 一句话定义

用一手案例对照具身世界模型的四条发展线索：统一多模态模型、执行导向评测、训练数据来源和物理／在线监测。这里归纳的是可追溯的案例，不是单篇论文的结果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 预测未来状态/观测的内部模型 |
| WAM | World Action Model | 联合未来与动作的具身策略 |
| MPC | Model Predictive Control | 模型内滚动搜索动作 |

## 为什么重要

画面看起来正确、生成动作可执行和策略能完成任务是三个不同问题。把数据、模型、评测环境和最终执行分别列出，才能判断该选哪一类证据。

## 核心机制：本组工作

| 工作 | Wiki 实体 | 文内角色 |
|------|-----------|----------|
| Cosmos 3 | [cosmos-3](../entities/cosmos-3.md) | 统一骨干处理文本/图像/视频/音频/动作的全模态世界基础模型。 |
| NVIDIA Cosmos | [nvidia-cosmos](../entities/nvidia-cosmos.md) | 1.0→2.5→3.0 平台；与 Newton 解析仿真互补。 |
| WorldArena | [paper-sa-2602-08971-worldarena-a-unified-benchmark-for-evaluating-pe](../entities/worldarena.md) | 对比视频质量与数据生成/策略评估/规划效用。 |
| RoboWM-Bench | [paper-robowm-bench-action-faithfulness](../entities/paper-rcl-2604-19092-robowm-bench-a-benchmark-for-evaluating-world-mo.md) | 把生成行为还原为机器人动作，在重建仿真中执行验证；实到仿对照不是逐条生成视频的真机验证。 |
| DreamDojo | [paper-hrl-stack-35-dreamdojo](../entities/paper-hrl-stack-35-dreamdojo.md) | 第一视角人类视频预训练，借潜动作建模后再用机器人数据做后训练。 |
| PlayWorld | [paper-playworld-autonomous-play-data](../entities/paper-playworld-autonomous-play-data.md) | 自主玩耍采集漏抓/滑动/碰撞/形变等失败长尾。 |
| Newton | [newton-physics](../entities/newton-physics.md) | 物理引擎提供几何/接触/约束，与神经 WM 融合。 |
| PIN-WM | [paper-sa-2504-16693-pin-wm-learning-physics-informed-world-models-fo](../entities/paper-sa-2504-16693-pin-wm-learning-physics-informed-world-models-fo.md) | 真实数据识别参数并补充视觉与未建模残差。 |
| Foresight（Zhang 等） | [paper-foresight-action-conditioned-failure-monitoring](../entities/paper-foresight-action-conditioned-failure-monitoring.md) | 在长程操作中用动作条件潜表征检测失败；不是安全保证或统一的端侧方案。 |

## 架构与路线图

```mermaid
flowchart TD
    Core["具身世界模型 · 趋势与判断"]
    T1["统一全模态世界基础模型"]
    T2["评测从画质转向效用与动作忠实性"]
    T3["人类视频与长尾失败数据扩展"]
    T4["解析物理引擎融合与在线安全监测"]

    Core --> T1
    Core --> T2
    Core --> T3
    Core --> T4

    T1 --> W1["Cosmos 3 (全模态骨干) · NVIDIA Cosmos (1.0->2.5->3.0)"]
    T2 --> W2["WorldArena (质量 vs 效用) · RoboWM-Bench (动作还原真机评测)"]
    T3 --> W3["DreamDojo (人视频+少量机数据) · PlayWorld (自主玩耍失败长尾)"]
    T4 --> W4["Newton (解析仿真) · PIN-WM (真实参数+残差) · Foresight (失败风险闭环)"]
```

## 工程实践

先按用途选评测：视频生成器看感知质量和动作条件一致性，模型内规划看候选排序，部署看执行结果与失败检测。用与真实任务相同的观测、动作和终止条件记录误差；报告分开列仿真、真实机器人、少量展示及未测项。

## 局限

这些项目的本体、训练数据、指标和评测场景不同，不能按单个数字排序或证明所有技术栈都在收敛到同一架构。监测器能识别部分失败，不等于自动恢复或安全认证。公众号综述负责提出分类，一手来源只支撑本页所列的技术事实。

## 关联页面

- [六路线技术地图](./embodied-wm-six-routes-technology-map.md)
- [Generative World Models](../methods/generative-world-models.md)

## 参考来源

- [一手资料核对记录](../../sources/sites/embodied-wm-route-outlook-primary-audit-20261208.md)

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)

## 推荐继续阅读

- [WorldArena 官方论文](https://arxiv.org/abs/2602.08971)
- [RoboWM-Bench v2 官方论文](https://arxiv.org/abs/2604.19092v2)
