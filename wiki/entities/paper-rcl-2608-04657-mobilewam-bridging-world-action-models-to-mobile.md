---
type: entity
tags:
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
- world-models
- survey-curated
- embodied-wm-six-routes
status: complete
updated: 2027-01-02
arxiv: '2608.04657'
summary: MobileWAM surpasses prior state-of-the-art mobile manipulation policies on ManiSkill-HAB and fine-tunes to a real ARX Lift2 mobile manipulator across diverse tasks with strong generalization.
related:
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../methods/vla.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
- ../overview/embodied-wm-six-routes-technology-map.md
- ../overview/embodied-wm-route-action.md
- ../concepts/world-action-models.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_04657_mobilewam-bridging-world-action-models-t.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
project_id: rcl-2608-04657-mobilewam-bridging-world-action-models-to-mobile
venue: curated
original:
  - ../../sources/papers/rcl_awesome_wam_2608_04657_mobilewam-bridging-world-action-models-t.md
authors:
  - "Zehua Fan"
  - "Junjie He"
  - "Wenxuan Song"
  - "Xi Wang"
  - "Wenqi Lyu"
  - "Linge Zhao"
  - "Fuhao Li"
  - "Zihan You"
  - "Yifei Yang"
  - "Kaiming Xu"
  - "Qi Jiang"
  - "Yue Jiang"
  - "Haoang Li"
  - "Cheng Chi"
  - "Feng Gao"
  - "Bailin Li"
  - "Yan Wang"
institutions: [tsinghua, sjtu, hkust-gz, seu, fudan, li-auto, ruc]
---

# MobileWAM

**MobileWAM: Bridging World Action Models to Mobile Manipulation with Chain-of-Foresight** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 430/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.04657v2 作者元数据](https://arxiv.org/abs/2608.04657v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2608.04657v2) 中明确匹配的已注册机构：Tsinghua University、Shanghai Jiao Tong University、Hong Kong University of Science and Technology (Guangzhou)、Southeast University、Fudan University、Li Auto、Renmin University of China。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

MobileWAM surpasses prior state-of-the-art mobile manipulation policies on ManiSkill-HAB and fine-tunes to a real ARX Lift2 mobile manipulator across diverse tasks with strong generalization.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

| MPC | Model Predictive Control | 滚动时域优化选动作 |

## 为什么重要

- MobileWAM surpasses prior state-of-the-art mobile manipulation policies on ManiSkill-HAB and fine-tunes to a real ARX Lift2 mobile manipulator across diverse tasks with strong generalization.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 430/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.04657> |
| 子类 / 象限 | 导航 · 记忆与长时序 · 高效推理与实时控制 · 四象限外 |

## 核心机制（归纳）

### 策展导读要点

MobileWAM surpasses prior state-of-the-art mobile manipulation policies on ManiSkill-HAB and fine-tunes to a real ARX Lift2 mobile manipulator across diverse tasks with strong generalization.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

### 方法流程图

```mermaid
flowchart LR
  OBS["移动操作观测与任务输入"] --> COF["MobileWAM 世界动作模型 (Chain-of-Foresight)"]
  COF --> SIM["ManiSkill-HAB 仿真策略评测"]
  COF -->|"真机微调"| REAL["ARX Lift2 移动操作真机部署"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.04657) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「MobileWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 源码运行时序图

**不适用**。论文声明在接收后发布代码，目前未核实到公开的训练或推理入口。

> 核对依据（2026-12-07）：<https://arxiv.org/abs/2608.04657>。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 项目资源与工程补充

### 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 行动主导型 |
| **出处** | （策展文未给 arXiv；以原文为准） |
| **文内角色** | 从机械臂扩展到移动操作的 WAM。 |

### 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [综述原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 指向的论文 / 项目页为准。
- **该路线该看的指标**：真机执行成功率、动作条件性（预测是否随动作改变）与推理时延。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

### 原文核对

ManiSkill-HAB SetTable 七个子任务平均 73.0%，普通 WAM 65.4%，只加 CoF 为 68.9%。ARX Lift2 真机最长任务成功率 15%，基线为 0%。

A800 上每次预测 938 ms，真机计算由两张 A800 经网络提供。主要失败包含定位误差和碰撞，论文未验证机载部署。

## 工程实践

记录底盘速度、手臂频率、观察视野和任务时域，分别查看共享、移动及操作专家的消融。

## 局限

论文的实机评估使用 ARX Lift2，其他平台需验证底盘与手臂的动作接口和时间同步。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [行动主导型 分类 hub](../overview/embodied-wm-route-action.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)

- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [vla](../methods/vla.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2608_04657_mobilewam-bridging-world-action-models-t.md`](../../sources/papers/rcl_awesome_wam_2608_04657_mobilewam-bridging-world-action-models-t.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.04657>

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.04657)

- [具身世界模型六路线原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ)
