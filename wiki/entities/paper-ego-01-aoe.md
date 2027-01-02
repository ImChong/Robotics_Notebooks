---
type: entity
tags: [paper, egocentric, ego-survey, embodied-ai, alibaba, baai, pku, ucas, zju]
status: complete
updated: 2027-01-02
arxiv: "2602.23893"
summary: "颈挂手机 + 端云协同：把「人人可采」的第一视角交互数据做成系统，而非实验室专用设备。"
original: ../../sources/papers/ego_survey_01_aoe.md
sources:
  - ../../sources/papers/ego_survey_01_aoe.md
  - ../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md
  - ../../sources/papers/ego_9_papers_catalog.md
related:
  - ../overview/ego-9-papers-technology-map.md
  - ../overview/ego-category-01-data-collection.md
authors:
  - "Bowen Yang"
  - "Zishuo Li"
  - "Yang Sun"
  - "Changtao Miao"
  - "Yifan Yang"
  - "Man Luo"
  - "Xiaotong Yan"
  - "Feng Jiang"
  - "Jinchuan Shi"
  - "Yankai Fu"
  - "Ning Chen"
  - "Junkai Zhao"
  - "Pengwei Wang"
  - "Guocai Yao"
  - "Shanghang Zhang"
  - "Hao Chen"
  - "Zhe Li"
  - "Kai Zhu"
---

# AoE

**AoE** 收录于 [具身智能研究室 · Ego 9 篇专题](https://mp.weixin.qq.com/s/4JQ1xa-cJ7J1ep_e4txNnA) **第 01/9** 篇，归类为 **01 数据采集**。

> 署名核对（2027-01-02）：[arXiv:2602.23893v2 作者元数据](https://arxiv.org/abs/2602.23893v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

颈挂手机 + 端云协同：把「人人可采」的第一视角交互数据做成系统，而非实验室专用设备。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称视角感知与控制 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要

- 它用的是更低门槛的方式：颈挂式手机支架、移动端应用、云端自动标注和过滤。这个设计背后的判断很直接：如果具身模型要继续 scaling，不能只依赖实验室里的机器人采集。
- **人类每天都在真实世界里完成大量操作任务。** 做饭、整理、搬放、购物、清洁，这些动作本身就包含丰富的视觉、接触和任务顺序。Ego 数据的价值，是把这些原本没有被机器人系统记录下来的经验，变成可以被整理、筛选和训练的数据源。

## 流程总览

```mermaid
flowchart TD
    A["端侧：颈挂手机 + Always-On App，轻量模型（手部检测、运动跟踪、开放集识别）检测到手物交互时触发录制"] --> B["本地去标识（人脸、文字）+ 用户审核授权后上传"]
    B --> C["边缘节点就近接入，云端异步跨区域同步"]
    C --> P1["1 相机标定：Camera2 读取出厂内参"]
    P1 --> P2["2 原子动作分割：Qwen3-VL + 人工校验"]
    P2 --> P3["3 相机轨迹估计：Lingbot-Depth + MegaSAM"]
    P3 --> P4["4 手部重建：HaWoR（MANO），经 SLAM 位姿转到世界坐标"]
    P4 --> P5["5 数据增强：Masquerade 式机器人替换 + 视频扩散背景替换"]
    P5 --> P6["6 质量控制：滤除运动学离群与高重投影误差，5% 人工抽检，失败样本入难例池重标注"]
    P6 --> O["训练就绪数据：末端轨迹 + 相机轨迹 + 语义标签"]
```

图依据：论文 §3.1–3.3 / Fig.1、Fig.3、Fig.4（六阶段编号取自 §3.2 正文）

## 核心机制（归纳）

### 1）策展导读要点

它用的是更低门槛的方式：颈挂式手机支架、移动端应用、云端自动标注和过滤。这个设计背后的判断很直接：如果具身模型要继续 scaling，不能只依赖实验室里的机器人采集。

### 2）策展导读要点

**人类每天都在真实世界里完成大量操作任务。** 做饭、整理、搬放、购物、清洁，这些动作本身就包含丰富的视觉、接触和任务顺序。Ego 数据的价值，是把这些原本没有被机器人系统记录下来的经验，变成可以被整理、筛选和训练的数据源。

### 3）策展导读要点

这里也有风险。手机采集的数据肯定不如专业设备干净，视角会抖，手会挡住物体，动作也不一定严格标准。但这类工作真正打开的，是一个规模问题：**如果人人都能低成本采集第一视角任务数据，具身数据的增长方式会发生变化。**

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 01/9 |
| 分组 | 01 数据采集 |
| 出处 | 2026 · arXiv |
| 论文/项目 | <https://arxiv.org/abs/2602.23893> |

## 结论

**AoE 押的是采集端而非模型端：用颈挂手机 + 端云协同把第一视角数据做成「人人可采」的系统，明知质量会下降，也要先把规模的门槛打开。**

- 起作用的是 **门槛设计** 而非设备精度：颈挂式手机支架、移动端应用、云端自动标注与过滤，背后的判断是具身模型继续 scaling 不能只依赖实验室机器人采集。
- 它赌的资源是 **人类日常操作本身**：做饭、整理、搬放、购物、清洁里已经含有视觉、接触与任务顺序，价值在于把这些原本没被记录的经验变成可整理、可筛选、可训练的数据源。
- 代价被明确承认：手机数据不如专业设备干净，**视角抖、手挡物体、动作不标准**；真正打开的是规模问题，不是质量问题。
- 边界：Ego 视频不天然等于机器人策略数据，仍须 **重建、对齐、重定向与物理过滤**；本页为策展编译，量化指标以原文 / 项目页为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [ego-9-papers-technology-map](../overview/ego-9-papers-technology-map.md)、[ego-category-01-data-collection](../overview/ego-category-01-data-collection.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. Ego 视频不会天然等于机器人策略数据；须经过重建、对齐、重定向与物理过滤。

## 关联页面

- 技术地图：[ego-9-papers-technology-map.md](../overview/ego-9-papers-technology-map.md)
- 分类 hub：[ego-category-01-data-collection.md](../overview/ego-category-01-data-collection.md)
- 原始 source：[ego_survey_01_aoe.md](../../sources/papers/ego_survey_01_aoe.md)
- [机器人学习数据管线 · Robot Learning Data Pipelines](../methods/robot-learning-data-pipelines.md)：AoE 构建了端侧颈挂手机触发采集与云端轨迹标定、动作分割和质量控制的流水线，将日常第一视角视频转为标准化的训练数据。
- [Auto-labeling Pipelines (自动化标注流水线)](../methods/auto-labeling-pipelines.md)：AoE 在云端自动管线中使用 Qwen3-VL 进行原子动作分割并结合 SLAM 与手部重建产出多模态标签，显著降低第一视角数据标注成本。

## 参考来源

- [ego_survey_01_aoe.md](../../sources/papers/ego_survey_01_aoe.md) — Ego 9 篇策展摘录
- [ego_9_papers_catalog.md](../../sources/papers/ego_9_papers_catalog.md) — 9 篇总表
- [wechat_embodied_ai_lab_ego_9_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_ego_9_papers_survey.md) — 微信公众号编译导读
- 论文/项目：<https://arxiv.org/abs/2602.23893>
- [arXiv PDF](https://arxiv.org/pdf/2602.23893)：已通读方法部分（实验与附录以略读为准）：摘要、§1 引言、§3 系统（3.1 硬件与 App、3.2 自动标注与质量过滤、3.3 分布式系统）

## 推荐继续阅读

- [机器人论文阅读笔记：EgoMimic](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/EgoMimic_Scaling_Imitation_Learning_via_Egocentric_Video/EgoMimic_Scaling_Imitation_Learning_via_Egocentric_Video.html)
- [Ego 9 篇技术地图](../overview/ego-9-papers-technology-map.md)
- [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md)
