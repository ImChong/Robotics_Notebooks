---
type: entity
tags: [paper, humanoid, motion-tracking, whole-body-control, teacher-student, cvae, reinforcement-learning, sim2real, unitree-g1, loco-manipulation, loco-manip-161-survey, sjtu, shanghai-ai-lab, pku, zju, fudan, hkust-gz, shanghaitech]
status: complete
updated: 2026-12-12
project_id: humanoid-unitracker
arxiv: "2507.07356"
venue: arXiv
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-01-motion-base-wbt.md
  - ../tasks/loco-manipulation.md
  - ../concepts/privileged-training.md
  - ../concepts/whole-body-tracking-pipeline.md
  - ../queries/humanoid-motion-tracking-method-selection.md
  - ./paper-twist.md
  - ./paper-humanoid-gpt.md
  - ./paper-yahmp.md
  - ./unitree-g1.md
original: ../../sources/papers/unitracker-arxiv-2507-07356v3.md
sources:
  - ../../sources/papers/unitracker-arxiv-2507-07356v3.md
  - ../../sources/papers/unitracker_arxiv_2507_07356.md
  - ../../sources/sites/humanoid-unitracker-github-io.md
  - ../../sources/repos/humanoid-unitracker.md
  - ../../sources/papers/loco_manip_161_survey_024_unitracker.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
summary: "UniTracker v3 为 G1 提供特权教师、CVAE 学生和可选残差快速适应；手腕锁定后输出 23D 关节目标，真机学生只用本体与运动参考。"
---

# UniTracker: Learning Universal Whole-Body Motion Tracker for Humanoid Robots（通用全身运动跟踪）

## 一句话定义

特权教师在仿真中学习跟踪，随后用 CVAE 在线蒸馏可部署学生；对特别困难的参考，arXiv v3 另增加冻结基座策略的残差解码器。部署侧用本体历史与运动参考，不用相机闭环。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WBT | Whole-Body Tracking | 全身参考运动跟踪 |
| CVAE | Conditional Variational Autoencoder | 条件变分自编码器；本文用于 latent 运动多样性建模 |
| PPO | Proximal Policy Optimization | Oracle 阶段策略优化算法 |
| SR | Success Rate | 跟踪成功率 |
| MPKPE | Mean Per Keypoint Position Error | 关键点位置平均误差 |
| PHC | Perpetual Humanoid Control | AMASS 动作可行性过滤（去过激序列） |
| SMPL | Skinned Multi-Person Linear Model | 人体网格参数化；AMASS 与 retarget 中间表示 |
| G1 | Unitree G1 Humanoid | 29 DoF 人形平台；本文控 23 DoF（锁腕） |
| OOD | Out-of-Distribution | 训练分布外参考动作 |
| MDM | Motion Diffusion Model | 文本→人体 motion 生成（下游之一） |
| GVHMR | （项目引用）单目视频→SMPL | 视频 motion 估计（下游之一） |

## 为什么重要

纯 MLP 学生从部分观测模仿教师时，可能丢失全局朝向和对应参考的不同动作方式。CVAE 学生的可部署先验与特权后验做匹配，旨在保留这些差别；异常参考则可以选用单独的适应模块，而不是宣称基座网络总能跟踪。

## 核心原理

- **Stage 1**：§II-B 的 AMASS 清洗和 PHC 过滤后得到 8,179 条训练动作；H2O 风格重定向到 G1。IsaacGym 中的教师以 PPO 训练，使用真实部署时不可直接取得的仿真刚体状态。29 DoF 是硬件规格，锁定六个腕自由度后策略动作是 23 维关节 PD 目标。
- **Stage 2**：§II-D 在线蒸馏，学生走到的状态由教师给出动作监督；后验用特权观测、先验用部署观测并用 KL 项匹配。基座解码器用本体观测和 latent；显式参考再直接送给解码器是消融变体，不是默认接口。部署先验仍用参考信号。
- **Stage 3**：§II-E 增加快速适应，冻结已训练参数，只用 RL 训残差解码器，再将残差与基座动作相加。难动作单独适应或批量适应，不能算同一未适应 checkpoint 的零样本成绩。

```mermaid
flowchart TB
  S["AMASS 清洗与 PHC 过滤"] --> R["G1 重定向参考"]
  R --> T["Stage 1：特权教师 PPO"]
  T --> D["Stage 2：CVAE 在线蒸馏"]
  D --> B["通用学生：本体历史与参考"]
  B --> O["23D 关节目标"]
  B --> A["困难参考：冻结基座训练残差"]
  A --> O
```

## 工程实践

先用同一重定向参考对照基础学生、无 CVAE 学生和残差适应版本，不把后两阶段或上游 MDM/GVHMR 的效果混在一起。v3 的部署输入按论文口径包含 25 步本体历史，参考由已有运动序列提供；用于从视频提取人体参考的 GVHMR 不是执行时的视觉反馈回路。

## 实验与评测

v3 Table II 的 **All AMASS Train Dataset** 为仿真对照（不是留出集或真机）：UniTracker 91.82% 成功率，未用 CVAE 的 DAgger 为 88.03%，从头训练为 72.22%。MPKPE 对应 82.57、85.01、104.49，同表还分开报告成功回合子集。Table III 的噪声实验及 Fig. 4 的 MuJoCo 示例是鲁棒性证据；Fig. 5 适应实验比较训练曲线，不是零样本成功率。G1 另有定性动作演示，不能引用这些百分比作真机指标。

## 与其他工作对比

[教师–学生 DAgger](../methods/teacher-student-dagger-training.md) 是训练过程；这里的关键是让后验与先验的 latent 对齐，再比较去掉 CVAE 的同类基线。与 [TWIST](./paper-twist.md) 同属全身执行层，而非动作语义规划层。

## 源码运行时序图

**不适用。** 作者站点和 [项目页镜像](https://github.com/yinkangning0124/Humanoid-UniTracker) 未见官方训练、残差快调或 G1 部署实现；上图为论文流程。未运行仿真或真机。

## 局限与风险

动作参考质量和重定向可行性仍决定上限，小样本实机演示不能覆盖训练集。旧版 v1 以两阶段为主，旧来源保留供历史对照；现有 v3 明确写了第三阶段，不能继续说它只有项目页提到。

## 结论

先明确是否需要跨参考通用跟踪，或允许为困难动作增加适应训练；两者的训练预算和指标不同。

## 关联页面

- [教师–学生 DAgger 训练](../methods/teacher-student-dagger-training.md) — 延伸阅读，对照教师示范与学生训练。

## 与其他页面的关系

- 161 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-01-motion-base-wbt.md](../overview/loco-manip-161-category-01-motion-base-wbt.md)
- 选型指南：[humanoid-motion-tracking-method-selection.md](../queries/humanoid-motion-tracking-method-selection.md)
- 同 teacher–student 线：[TWIST](./paper-twist.md)
- Scaling 对照：[Humanoid-GPT](./paper-humanoid-gpt.md)、[YAHMP](./paper-yahmp.md)

## 参考来源

- [arXiv v3 全文核对](../../sources/papers/unitracker-arxiv-2507-07356v3.md)

- [unitracker_arxiv_2507_07356.md](../../sources/papers/unitracker_arxiv_2507_07356.md) — 旧版 v1 历史归档，不与 v3 表格并用
- [humanoid-unitracker-github-io.md](../../sources/sites/humanoid-unitracker-github-io.md) — 项目页与 Code 未启用结论
- [humanoid-unitracker.md](../../sources/repos/humanoid-unitracker.md) — GitHub 镜像仓结构
- [loco_manip_161_survey_024_unitracker.md](../../sources/papers/loco_manip_161_survey_024_unitracker.md) — 161 篇策展摘录
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
- [Privileged Training 概念页](../concepts/privileged-training.md)
- 官方 arXiv PDF：<https://arxiv.org/pdf/2507.07356>
