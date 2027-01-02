---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2027-01-02
arxiv: "2507.12440"
venue: "curated"
summary: "EgoVLA 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、潜变量/动作 token预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。"
original:
  - ../../sources/papers/loco_manip_161_survey_161_egovla.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
sources:
  - ../../sources/papers/loco_manip_161_survey_161_egovla.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-10-ego-video.md
  - ../tasks/loco-manipulation.md
authors:
  - "Ruihan Yang"
  - "Qinxi Yu"
  - "Yecheng Wu"
  - "Rui Yan"
  - "Borui Li"
  - "An-Chieh Cheng"
  - "Xueyan Zou"
  - "Yunhao Fang"
  - "Xuxin Cheng"
  - "Ri-Zhao Qiu"
  - "Hongxu Yin"
  - "Sifei Liu"
  - "Song Han"
  - "Yao Lu"
  - "Xiaolong Wang"
institutions: [mit, nvidia, ucsd, uiuc]
---

# EgoVLA

**EgoVLA** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 161/161** 篇，归类为 **10 从人类第一视角视频学习**。

> 署名核对（2027-01-02）：[arXiv:2507.12440v3 作者元数据](https://arxiv.org/abs/2507.12440v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2507.12440v3) 中明确匹配的已注册机构：MIT、NVIDIA、UC San Diego、UIUC。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

EgoVLA 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、潜变量/动作 token预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- EgoVLA 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、潜变量/动作 token预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。
- 人形 Loco-Manip 161 篇 **#161/161** · 从人类第一视角视频学习。

## 核心机制（归纳）

### 策展导读要点

EgoVLA 的实现路径是先把语言指令、相机图像/多视角观测、本体状态与关节序列编码成多模态表征，再用ACT/行为克隆模仿学习、VLA 多模态动作模型、潜变量/动作 token预测全身轨迹/动作序列、末端执行器/腕手目标。关键点是保留 VLM 的语义理解，同时增加机器人状态和动作头，避免只停留在语言规划。

### 方法流程图

```mermaid
flowchart LR
    In["人类第一视角视频 / 语言指令 / 相机图像 / 本体状态与关节"] --> Enc["保留 VLM 语义理解的多模态表征"]
    Enc --> Head["新增机器人状态与动作头 (ACT/行为克隆 + VLA 模型 + 潜变量/动作 token)"]
    Head --> Out["全身轨迹与动作序列 / 末端执行器与腕手目标"]
```

## 工程实践与常见误区

- **共训与对齐前提：** 将人类第一视角腕/手动作映射到双臂或人形策略前，须对齐相机视角与关节/末端控制空间；仅保留语言规划而不加动作头无法直接落到真机连续控制。

### 源码运行时序图

官方仓库 `RchalYang/EgoVLA_Release` 提供仿真训练与策略运行入口 `human_plan/ego_bench_eval/fullpretrain_p30_h5_transv2.sh`、`human_plan/ego_bench_eval/ik_agent_30hz.py` 与模块 `VILA/llava/cli/eval.py`（检出类/函数 `MiCS_AllGatherCoalescedHandle, MiCS_Init, lstr`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as human_plan/ego_bench_eval/fullpretrain_p30_h5_tr
    participant ENV as human_plan/ego_bench_eval/ik_agent_30hz.py
    participant POL as VILA/llava/cli/eval.py
    participant SIM as tqdm
    CLI->>ENV: Parse args & initialize environment via lstr
    ENV->>SIM: Step physics & sample observations/rewards
    SIM-->>POL: Feed proprioception / visual observation tensor
    POL->>ENV: Compute action via MiCS_AllGatherCoalescedHandle and log rollout/checkpoint
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 161/161 |
| 分组 | 10 从人类第一视角视频学习 |
| 原文题目 | EgoVLA: Learning Vision-Language-Action Models from Egocentric Human Videos |
| 机构 | UC San Diego、MIT、NVIDIA |
| 发表日期 | 2025年7月18日 |
| 论文/项目 | https://rchalyang.github.io/EgoVLA/ |

## 评测与指标

- 本条目为 161 篇清单索引条目，**未搬运原文量化 benchmark 与实机指标**；评测口径与具体数值以原文 PDF / 项目页为准。
- 评测原始出处：[原文 / 项目页](https://rchalyang.github.io/EgoVLA/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-10-ego-video.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**EgoVLA 的核心主张是「人类第一视角视频也能当机器人训练数据」：保留 VLM 的语义理解，再挂上机器人状态输入与动作头，逼模型不要只停在语言规划层。**

- 关键改动在接口而非骨干：加机器人状态与动作头，输出末端执行器/腕手目标与全身轨迹，而不是输出文本计划。
- 训练路径是行为克隆加 VLA 多模态动作模型加潜变量/动作 token，语义能力靠继承、执行能力靠新增的动作分支。
- 固有代价是跨形态对齐：数据源是人类第一视角视频，人手到机器人腕手的映射是这条路线绕不开的问题。
- 作为 161 篇的收尾条目，它代表 10「从人类第一视角视频学习」整组的坐标；有项目页与外部深读笔记入口，量化指标以原文为准。

## 与其他工作对比

- 与 [humanoid-loco-manip-161-papers-technology-map](../overview/humanoid-loco-manip-161-papers-technology-map.md)、[loco-manip-161-category-10-ego-video](../overview/loco-manip-161-category-10-ego-video.md)、[loco-manipulation](../tasks/loco-manipulation.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [模仿学习](../methods/imitation-learning.md) — 延伸阅读，了解从示范或参考动作学习。

## 关联页面

- 跨人类形态与真实机器人之间的动力学、手部运动学和接触遮挡差异仍需真实机器人数据协同锚定；当前条目偏策展定位，具体消融表格以 arXiv:2507.12440 原文为准。

### 与其他页面的关系

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-10-ego-video.md](../overview/loco-manip-161-category-10-ego-video.md)
- 原始 source：[loco_manip_161_survey_161_egovla.md](../../sources/papers/loco_manip_161_survey_161_egovla.md)

## 参考来源

- [loco_manip_161_survey_161_egovla.md](../../sources/papers/loco_manip_161_survey_161_egovla.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：EgoVLA](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/EgoVLA__Learning_Vision-Language-Action_Models_from_Egocentric_Human_Videos/EgoVLA__Learning_Vision-Language-Action_Models_from_Egocentric_Human_Videos.html)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- 同题深读/既有实体：[paper-loco-manip-161-161-egovla](../entities/paper-loco-manip-161-161-egovla.md)
