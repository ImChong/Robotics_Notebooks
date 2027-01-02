---
type: entity
tags: [paper, loco-manipulation, loco-manip-survey, humanoid, hkust-gz, xiaomi-robotics, hkust, tsinghua]
status: complete
updated: 2027-01-02
arxiv: "2606.09286"
summary: "解耦命令（速度目标 [vx, vy, vyaw] + 0/1 交互阶段指示；物体状态不是命令，由 student 从深度图推断）+ 视觉，敏捷搬推拉滑板交互（依据 arXiv:2606.09286v1 §3.1、§3.3）。"
original: ../../sources/papers/loco_manip_survey_05_vaic.md
sources:
  - ../../sources/papers/loco_manip_survey_05_vaic.md
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md
  - ../../sources/papers/loco_manip_8_papers_catalog.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-07-loco-manip-interface.md
  - ../overview/loco-manip-8-papers-technology-map.md
  - ../overview/loco-manip-category-03-command-controller.md
authors:
  - "Dongting Li"
  - "Qianyang Wu"
  - "Xingyu Chen"
  - "Liang Li"
  - "Yuhang Lin"
  - "Sikai Wu"
  - "Guoyao Zhang"
  - "Mingliang Zhou"
  - "Diyun Xiang"
  - "Qiang Zhang"
  - "Renjing Xu"
  - "Jianzhu Ma"
---

# VAIC

**VAIC** 收录于 [具身智能研究室 · Loco-Manip 8 篇周报](https://mp.weixin.qq.com/s/Ez87ljBYmCyIpLKjMjEyaQ) **第 05/8** 篇，归类为 **03 命令空间与控制器**。

> 署名核对（2027-01-02）：[arXiv:2606.09286v1 作者元数据](https://arxiv.org/abs/2606.09286v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

解耦命令（速度目标 [vx, vy, vyaw] + 0/1 交互阶段指示；物体状态不是命令，由 student 从深度图推断）+ 视觉，敏捷搬推拉滑板交互（依据 arXiv:2606.09286v1 §3.1、§3.3）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- 解耦命令（速度目标 [vx, vy, vyaw] + 0/1 交互阶段指示；物体状态不是命令，由 student 从深度图推断）+ 视觉，敏捷搬推拉滑板交互（依据 arXiv:2606.09286v1 §3.1、§3.3）。

## 流程总览

```mermaid
flowchart TD
    DATA["人-物交互数据重定向到人形<br/>+ 物体几何模板 P"] --> CMD["解耦命令 u_t = (v_t, c_t)<br/>速度目标 [vx, vy, vyaw] + 交互阶段指示 c_t∈{0,1}<br/>训练时从重定向参考动作中提取"]
    subgraph S1["Stage 1：teacher 训练 + student 热身"]
        PE["Privilege Encoder<br/>输入：参考动作、物体几何、本体感觉、环境状态"] --> ZP["特权 latent z_priv"]
        ZP --> TA["Teacher Actor（PPO）+ 本体感觉"]
        TA --> TACT["teacher 动作"]
        TACT -->|"行为克隆 L_actor"| SA1["Student Actor"]
        CMD --> SA1
        OA1["Object Adapter / Privilege Adapter<br/>监督回归物体状态与 z_priv（深度输入置零）"]
    end
    subgraph S2["Stage 2：视觉引导 student 探索（PPO）"]
        D["噪声深度流 d_t"] --> DE["CNN-GRU Depth Encoder"]
        DE --> OA["Object Adapter：估计物体状态"]
        CMD2["v_t, c_t + 本体感觉"] --> OA
        OA --> PA["Privilege Adapter：结合模板 P 重建 z_priv"]
        PA --> SA["Student Actor"]
        CMD2 --> SA
        SA --> ACT["关节动作"]
        ACT -.->|"自身 rollout 在线更新适配器"| OA
    end
    S1 --> S2
    S2 --> DEP["真机部署：板载深度（RealSense D435i）+ 本体感觉 + 用户命令"]
```

图依据：论文 §3 Methodology / Fig.2

## 核心机制（归纳）

### 1）策展导读要点

解耦命令（速度目标 [vx, vy, vyaw] + 0/1 交互阶段指示；物体状态不是命令，由 student 从深度图推断）+ 视觉，敏捷搬推拉滑板交互（依据 arXiv:2606.09286v1 §3.1、§3.3）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 05/8 |
| 分组 | 03 命令空间与控制器 |
| 出处 | 2026 · arXiv:2606.09286 |
| 论文/项目 | <https://vaic-humanoid.github.io/> |

## 结论

**VAIC 的取舍落在命令空间：把速度目标与 0/1 交互阶段指示解耦成显式命令维度（物体状态由 student 从深度图推断，不属于命令）并叠加视觉，用接口设计换取搬/推/拉/滑板这类敏捷交互的可控性。**

- 它在 Loco-Manip 8 篇里被归入 **03 命令空间与控制器**（#05/8），说明贡献点是控制器的输入约定，而不是新的运控基座或数据管线。
- 解耦命令的代价是这些维度需要由上层给出；论文中速度目标来自用户（如手柄）、阶段指示为 0/1 二值，训练时二者从重定向参考动作中提取（§3.1）；本页停留在清单索引，未交代上层规划。
- 本页为策展编译级条目，消融与实机协议以原文 PDF / 项目页 <https://vaic-humanoid.github.io/> 为准。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他工作对比

- 与 [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)、[motion-cerebellum-category-07-loco-manip-interface](../overview/motion-cerebellum-category-07-loco-manip-interface.md)、[loco-manip-8-papers-technology-map](../overview/loco-manip-8-papers-technology-map.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 常见误区与局限

1. 策展编译不能替代原文消融与实机协议；量化指标以 PDF 为准。

## 关联页面

- 技术地图：[loco-manip-8-papers-technology-map.md](../overview/loco-manip-8-papers-technology-map.md)
- 分类 hub：[loco-manip-category-03-command-controller.md](../overview/loco-manip-category-03-command-controller.md)
- 原始 source：[loco_manip_survey_05_vaic.md](../../sources/papers/loco_manip_survey_05_vaic.md)

## 关联页面

- [机器人策略学习](../methods/robot-policy-learning.md)：了解策略训练与评估。

## 参考来源

- [loco_manip_survey_05_vaic.md](../../sources/papers/loco_manip_survey_05_vaic.md) — Loco-Manip 8 篇策展摘录
- [loco_manip_8_papers_catalog.md](../../sources/papers/loco_manip_8_papers_catalog.md)
- [wechat_embodied_ai_lab_loco_manip_8_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_loco_manip_8_papers_survey.md)
- 论文/项目：<https://vaic-humanoid.github.io/>
- [arXiv PDF](https://arxiv.org/pdf/2606.09286)：已通读方法部分（实验与附录以略读为准）：摘要、§3 Methodology（3.1-3.3，Fig.2）；§4 实验略读
- 核对（2026-11-02）：对照 arXiv:2606.09286v1 摘要、§1、§3.1、§3.3，命令 u_t=(v_t,c_t) 仅含速度目标与二值交互阶段指示，物体状态由 Object Adapter 从深度流推断；已改一句话定义/summary/导读/结论，流程总览图本已一致未改。
- [motion_cerebellum_64_catalog](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 推荐继续阅读

- [Loco-Manip 8 篇技术地图](../overview/loco-manip-8-papers-technology-map.md)
- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
