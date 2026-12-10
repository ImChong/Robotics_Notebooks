---

type: entity
tags: [paper, world-models, shenlan-survey, open-source, bytedance]
status: complete
updated: 2026-12-10
arxiv: "2312.13139"
venue: ICLR 2024
summary: "GPT 风格端到端预测动作+未来图像；大规模视频预训练后机器人微调。"
related:
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-02-joint.md
  - ../overview/robot-world-models-training-loop-taxonomy.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
  - ./paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../overview/humanoid-motion-intelligence-day5-world-models-decision.md
sources:
  - ../../sources/papers/shenlan_wm_survey_09_gr1.md
  - ../../sources/papers/shenlan_world_models_15_reference_catalog.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
  - ../../sources/repos/gr-1.md
  - ../../sources/repos/paper_shenlan_wm_09_gr1.md
  - ../../sources/papers/rcl_awesome_wam_ref_e1a2abbaffcea1e2e971_unleashing-large-scale-video-generative.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original:
  - ../../sources/papers/shenlan_wm_survey_09_gr1.md
---

# GR-1

**GR-1: Video Generative Pre-training for Manipulation** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 09/15** 篇，归类为 **02 联合架构**。

## 一句话定义

GPT 风格端到端预测动作+未来图像；大规模视频预训练后机器人微调。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- GPT 风格端到端预测动作+未来图像；大规模视频预训练后机器人微调。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 02**。

## 流程总览

```mermaid
flowchart TD
    subgraph PRE["阶段一：视频生成式预训练"]
        V["Ego4D 视频片段 (3s)<br/>+ 语言标注"] --> PT["GR-1 预测未来帧 o(t+Δt)"]
        PT --> LV1["Lvideo：像素空间 MSE"]
    end
    subgraph IN["输入编码"]
        L["语言 l → CLIP 文本编码器 (冻结)"]
        O["图像 o → MAE 预训练 ViT (冻结)<br/>CLS + patch → Perceiver Resampler"]
        S["机器人状态 s<br/>(末端 6D 位姿 + 夹爪开合) → 线性层"]
    end
    subgraph FT["阶段二：机器人数据微调"]
        R["机器人轨迹 (l, o, s, a)"] --> G["GR-1 因果 Transformer<br/>token 序列含 [OBS] 与 [ACT]"]
        G --> OBS["[OBS] + mask token → 视觉解码器 → 未来帧"]
        G --> ACT["[ACT] → 线性层 → 机械臂与夹爪动作"]
        OBS --> LV2["Lvideo (MSE)"]
        ACT --> LA["Larm (Smooth-L1) + Lgripper (BCE)"]
    end
    PRE -->|"权重初始化"| FT
    IN --> G
    IN --> PT
    LV2 --> LF["Lfinetune = Larm + Lgripper + Lvideo"]
    LA --> LF
```

图依据：论文 §3.1–3.3 / Fig.1–2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 09/15 |
| 路线 | 02 联合架构 |
| 出处 | ICLR 2024 |
| 文内引用 | 358（2026-06-02，策展） |
| arXiv | [2312.13139](https://arxiv.org/abs/2312.13139) |

## 核心机制（归纳）

### 1）GPT 风格因果 Transformer，无扩散

GR-1 是 GPT 风格因果 Transformer：输入语言（冻结 CLIP 文本编码器）、观测图像（冻结 MAE ViT，CLS + patch 经 Perceiver Resampler）、机器人状态，输出下一步动作与未来图像；损失为未来帧像素 MSE、机械臂动作 Smooth-L1、夹爪动作 BCE，论文未使用扩散或其他生成式解码（依据 arXiv:2312.13139 §3.2–§3.3）。

### 2）训练配方

Ego4D（>3,500 小时，取 3s 片段）视频生成式预训练，再在机器人数据上微调；预训练与微调阶段均冻结 CLIP 与 MAE 编码器（依据 §3.3）。

## 结论

**GR-1 代表联合架构的路线取舍：把动作与未来图像放进同一个 GPT 风格骨干，用大规模视频预训练换操控端到端的表征。**

- 论文结论：统一的 GPT 风格 Transformer + 大规模视频生成式预训练，CALVIN ABCD→D 成功率 88.9% → 94.9%，ABC→D 零样本 53.3% → 85.4%（依据摘要）；「减少级联误差累积」是策展归纳，论文未做此对比。
- 训练配方是「大规模视频预训练 → 机器人数据微调」，因此效果高度取决于预训练视频域与下游操控域的匹配程度。
- 本页为 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 02** 的清单索引条目（ICLR 2024，引用 358）；引用量与下游增益无线性关系，量化指标以原文为准。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 实验调用者
  participant E as evaluate_calvin.py
  participant G as GR1CalvinEvaluation
  participant C as CALVIN 环境
  participant O as 任务 oracle
  U->>E: 配置模型和数据集
  E->>C: 恢复当前子任务初始状态
  E->>G: 传入观测和语言条件
  G->>E: 返回动作
  E->>C: 步进环境
  E->>O: 判定子任务完成
```

图覆盖 GR-1 的 CALVIN 评估。与论文对比分数时应锁定数据拆分和任务序列。

> 核对依据（2026-12-07）：[`bytedance/GR-1@4a2e956b`](https://github.com/bytedance/GR-1/tree/4a2e956bb497586d82489eb4c98b27fb82b5ff47) 的 [`evaluate_calvin.py`](https://github.com/bytedance/GR-1/blob/4a2e956bb497586d82489eb4c98b27fb82b5ff47/evaluate_calvin.py)、[`evaluation/calvin_evaluation.py`](https://github.com/bytedance/GR-1/blob/4a2e956bb497586d82489eb4c98b27fb82b5ff47/evaluation/calvin_evaluation.py)。

## 常见误区

1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 实验与评测

- **CALVIN 长程语言操作基准（Table 1，仅用 1% 带语言标注轨迹微调）**：
  - `ABCD→D`：连续完成 1–5 项任务成功率 **94.9% / 89.6% / 84.4% / 78.9% / 73.1%**，平均完成长度 **Avg. Len. = 4.21**（优于 `HULC` 3.06、`RT-1` 2.45、`MT-R3M` 2.08）。
  - `ABC→D`（零样本未见场景 D）：1–5 任务连续完成率 **85.4% / 71.2% / 59.6% / 49.7% / 40.1%**，Avg. Len. **3.06**（优于 `RT-1` 0.90、`MT-R3M` 0.93、`HULC` 0.67）。
  - 消融（Table 4–5）：去掉 Ego4D 视频预训练仅保留未来帧预测时，`ABCD→D` Avg. Len. 降至 **3.82**；同时去掉视频预测降至 **3.33**。
- **真机实验（7-DoF Kinova Gen2，Table 2）**：物体搬运 `Seen Objects` **0.79**、`Unseen Instances` **0.73**、`Unseen Categories` **0.30**；铰接物体开/关抽屉 **0.75**。

## 与其他页面的关系

- 路线 hub：[world-models-route-02-joint.md](../overview/world-models-route-02-joint.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 原始 source：[shenlan_wm_survey_09_gr1.md](../../sources/papers/shenlan_wm_survey_09_gr1.md)

### 原文核对

CALVIN 的连续任务平均完成数在 ABCD→D 为 4.21，在未见场景 ABC→D 为 3.06。保留未来预测但取消视频预训练时，ABCD→D 降至 3.82。真机在未见物体类别上的成功率是 30%，明显低于未见实例的 73%。

未来帧预测有遮挡细节丢失。仿真中更远预测并未持续增益，无预训练的消融以 3 步优于 1 步和 5 步。

## 工程实践

统一 CALVIN split 与序列初态，保留多步完成率。真机结果按独立的传感器及任务设置记录。

## 局限

论文中的 CALVIN 和真机实验各有条件。按论文身份识别 GR-1，避免和同名项目混用。

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。
- [机器人视觉感知](../methods/robot-visual-perception.md)：了解视觉观测与机器人接口。
- [Awesome World-Action Models（RCL）](./paper-rcl-wam-robot-learning-control-survey.md)
- [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- [人形运动智能 Day 5：世界模型与决策](../overview/humanoid-motion-intelligence-day5-world-models-decision.md)

## 参考来源

- [GR-1 源码归档](../../sources/repos/paper_shenlan_wm_09_gr1.md)（<https://github.com/ByteDance-Seed/GR-1>）

- [GR-1 源码归档](../../sources/repos/gr-1.md)（<https://github.com/ByteDance-Seed/GR-1>）

- [shenlan_wm_survey_09_gr1.md](../../sources/papers/shenlan_wm_survey_09_gr1.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)
- [RCL Awesome WAM 策展摘录](../../sources/papers/rcl_awesome_wam_ref_e1a2abbaffcea1e2e971_unleashing-large-scale-video-generative.md)
- [RCL Awesome WAM 列表总表](../../sources/papers/rcl_awesome_wam_catalog.md)
- [RCL Awesome WAM 仓库归档](../../sources/repos/awesome-world-action-models-rcl.md)
- 核对（2026-11-02）：对照 arXiv:2312.13139 摘要、§3.2–§3.3，核心机制「扩散/自回归骨干」改为 GPT 风格因果 Transformer（MSE / Smooth-L1 / BCE，无扩散）；流程图与论文一致，未改。
- [arXiv PDF](https://arxiv.org/pdf/2312.13139)：已通读方法部分（实验与附录以略读为准）：§3.1 问题定义、§3.2 架构（输入/网络/输出）、§3.3 训练

## 推荐继续阅读

- [arXiv:2312.13139](https://arxiv.org/abs/2312.13139) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)
