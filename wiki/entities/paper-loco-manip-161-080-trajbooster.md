---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "TrajBooster 的实现路径是先把相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、IK/动作重定向预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。"
original: ../../sources/papers/loco_manip_161_survey_080_trajbooster.md
sources:
  - ../../sources/papers/loco_manip_161_survey_080_trajbooster.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-03-visuomotor.md
  - ../tasks/loco-manipulation.md
---

# TrajBooster

**TrajBooster** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 080/161** 篇，归类为 **03 视觉感知驱动的人形移动操作**。

## 一句话定义

TrajBooster 的实现路径是先把相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、IK/动作重定向预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- TrajBooster 的实现路径是先把相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、IK/动作重定向预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。
- 人形 Loco-Manip 161 篇 **#080/161** · 视觉感知驱动的人形移动操作。

## 核心机制（归纳）

### 策展导读要点

TrajBooster 的实现路径是先把相机图像/多视角观测、本体状态与关节序列、遥操作/外骨骼数据编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、IK/动作重定向预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

### 方法流程图

```mermaid
flowchart LR
    In["多视角观测/本体状态/遥操作与外骨骼数据"] --> Enc["多模态表征编码 (保留 VLM 语义与状态/动作头)"]
    Enc --> Traj["ACT/行为克隆 + VLA 动作模型 (Trajectory-Centric)"]
    Traj --> IK["IK/动作重定向"]
    IK --> Out["全身轨迹/动作序列与末端/腕手目标"]
```

## 工程实践

### 源码运行时序图

官方仓库 `jiachengliu3/OpenTrajBooster` 提供模型推理/评测/部署入口 `VLA_model/gr00t_modified_for_OpenWBC/inference_deploys/image_server/image_client.py`、`g1_deploy/HomieDeploy/g1_gym_deploy/envs/lcm_agent_infer.py` 与 `g1_deploy/avp_teleoperate/teleop/image_server/image_client.py`（代码检出 `ImageClient, LCMAgent, zmq_listener`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as VLA_model/gr00t_modified_for_OpenWBC/inference_d
    participant SRV as g1_deploy/HomieDeploy/g1_gym_deploy/envs/lcm_age
    participant MOD as g1_deploy/avp_teleoperate/teleop/image_server/im
    participant ROB as cv2
    CLI->>SRV: Start policy runner via zmq_listener
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model ImageClient
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 080/161 |
| 分组 | 03 视觉感知驱动的人形移动操作 |
| 原文题目 | TrajBooster: Boosting Humanoid Whole-Body Manipulation via Trajectory-Centric Learning |
| 机构 | Limited Teleoperation Data |
| 发表日期 | 2026年3月19日 |
| 论文/项目 | https://jiachengliu3.github.io/TrajBooster |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://jiachengliu3.github.io/TrajBooster)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-03-visuomotor.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**TrajBooster 的题眼是 trajectory-centric learning：以轨迹为中心去 boost 人形全身操作，而策展视角把它归入多模态编码 + 模仿学习/VLA + IK 重定向的视觉驱动路线。**

- 机制主线：相机/多视角观测、本体状态与关节序列、遥操作/外骨骼数据 → 多模态表征 → ACT/行为克隆、VLA 动作模型与 IK/动作重定向 → 全身轨迹与末端执行器/腕手目标；重定向是把轨迹这一层落到具体本体的关键接口。
- 本页「机构」一栏填的是「Limited Teleoperation Data」，明显是抽取残留而非真实单位；引用作者与机构前必须回 [原文 / 项目页](https://jiachengliu3.github.io/TrajBooster) 核对。
- 本条目为 **清单坐标**（080/161 · 03 视觉感知驱动的人形移动操作，2026-03-19）：boosting 的实际增益幅度、数据规模与实机指标均未搬运；单篇工作不自动解决底层 WBC 鲁棒性。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-03-visuomotor](../overview/loco-manip-161-category-03-visuomotor.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-03-visuomotor.md](../overview/loco-manip-161-category-03-visuomotor.md)
- 原始 source：[loco_manip_161_survey_080_trajbooster.md](../../sources/papers/loco_manip_161_survey_080_trajbooster.md)

## 参考来源

- [loco_manip_161_survey_080_trajbooster.md](../../sources/papers/loco_manip_161_survey_080_trajbooster.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-080-trajbooster](../entities/paper-loco-manip-161-080-trajbooster.md)
