---
type: overview
tags: [survey, humanoid, motion-retargeting, motion-tracking, wechat, yuanxq]
status: complete
updated: 2026-12-22
related:
  - ../concepts/motion-retargeting.md
  - ../concepts/motion-retargeting-pipeline.md
  - ./hub-motion-retargeting.md
  - ../methods/motion-retargeting-gmr.md
  - ../methods/neural-motion-retargeting-nmr.md
  - ../methods/reactor-physics-aware-motion-retargeting.md
  - ../entities/paper-supermimic.md
  - ../entities/blinkmimic.md
  - ../entities/paper-umr-unified-motion-retargeting.md
  - ../entities/paper-hrl-stack-03-omniretarget.md
  - ../entities/paper-core.md
  - ../entities/paper-vicar-contact-aware-video-imitation.md
  - ../entities/paper-kdmr.md
  - ../entities/paper-spark-skeleton-aligned-retargeting.md
  - ../entities/paper-notebook-dynaretarget-dynamically-feasible-retargeting-us.md
  - ../entities/paper-shooting-for-contact.md
  - ../entities/paper-sample-simulate-select.md
  - ../entities/paper-mimicx.md
  - ../entities/paper-fast-motion-retargeting-pipeline-humanoid.md
original:
  - ../../sources/papers/supermimic_arxiv_2610_28480.md
  - ../../sources/papers/blinkmimic_arxiv_2611_16422.md
  - ../../sources/papers/gmr_retargeting_matters_reading_motion_retargeting_arxiv_2510_02252.md
  - ../../sources/papers/umr_unified_motion_retargeting_arxiv_2609_02134.md
  - ../../sources/papers/omniretarget_reading_arxiv_2509_26633_or3.md
  - ../../sources/sites/core-page.md
  - ../../sources/papers/health-rank500-391-vicar-contact-aware-video-imitation.md
  - ../../sources/papers/kdmr_arxiv_2603_09956.md
  - ../../sources/papers/spark_skeleton_aligned_retargeting_arxiv_2603_11480.md
  - ../../sources/papers/dynaretarget_arxiv_2602_06827.md
  - ../../sources/papers/shooting_for_contact_arxiv_2608_03116.md
  - ../../sources/papers/inbound200-20261212-270-paper-sample-simulate-select.md
  - ../../sources/papers/reactor_rl_physics_aware_motion_retargeting.md
  - ../../sources/papers/next-inbound-health-20261212-238.md
  - ../../sources/papers/neural_motion_retargeting_nmr.md
  - ../../sources/papers/fast-motion-retargeting-pipeline-humanoid_arxiv_2610_28470.md
  - ../../sources/repos/rimkit-core-2026-12.md
sources:
  - ../../sources/papers/supermimic_arxiv_2610_28480.md
  - ../../sources/papers/blinkmimic_arxiv_2611_16422.md
  - ../../sources/papers/gmr_retargeting_matters_reading_motion_retargeting_arxiv_2510_02252.md
  - ../../sources/papers/umr_unified_motion_retargeting_arxiv_2609_02134.md
  - ../../sources/papers/omniretarget_reading_arxiv_2509_26633_or3.md
  - ../../sources/sites/core-page.md
  - ../../sources/papers/health-rank500-391-vicar-contact-aware-video-imitation.md
  - ../../sources/papers/kdmr_arxiv_2603_09956.md
  - ../../sources/papers/spark_skeleton_aligned_retargeting_arxiv_2603_11480.md
  - ../../sources/papers/dynaretarget_arxiv_2602_06827.md
  - ../../sources/papers/shooting_for_contact_arxiv_2608_03116.md
  - ../../sources/papers/inbound200-20261212-270-paper-sample-simulate-select.md
  - ../../sources/papers/reactor_rl_physics_aware_motion_retargeting.md
  - ../../sources/papers/next-inbound-health-20261212-238.md
  - ../../sources/papers/neural_motion_retargeting_nmr.md
  - ../../sources/papers/fast-motion-retargeting-pipeline-humanoid_arxiv_2610_28470.md
  - ../../sources/repos/rimkit-core-2026-12.md
  - ../../sources/blogs/wechat_yuanxq_retargeting_general_tracking_2026-11-05.md
  - ../../sources/papers/gmr_retargeting_matters_arxiv_2510_02252.md
summary: "对照 16 个重定向与跟踪方法，按身体对应、接触约束、动力学与执行反馈选择指标，并核对 BlinkMimic 论文和 CoRe 软件入口。"
---

# 训练加速之后的重定向：16 个方法阅读坐标（2026-11）

## 一句话定义

重定向先把人体动作映射到机器人，再用接触与执行结果检验参考轨迹。下面按训练、几何映射、动力学求解和执行反馈比较 16 个方法。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GMR | General Motion Retargeting | 基于 IK 的通用人体→人形运动学重定向 |
| DSMS | Direct Simulation-based Multiple Shooting | Shooting for Contact 的核心：仿真器在环的直接多重打靶，把长轨迹拆成多个仿真片段并要求衔接 |
| SBTO | Sampling-Based Trajectory Optimization | DynaRetarget 用的采样式轨迹优化 |
| GRF | Ground Reaction Force | KDMR 用来推断接触日程的地面反力 |
| WBT | Whole-Body Tracking | 全身动作跟踪策略 |
| IK | Inverse Kinematics | 运动学逆解 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

- 重定向伪影（穿模、自碰撞、脚滑、不可行力矩）会被原样交给跟踪策略；文章把这一层看作训练加速后仍落后的环节。
- 16 个方法名字相近、层次不同（有的是跟踪训练，有的是重定向求解，有的是数据学习），读时容易混；按「它改的是哪一层」分段能避免把 SuperMimic 与重定向方法直接比较。
- 入库时发现若干口径问题（例如 GMR 页曾把 TWIST 的 arXiv 编号当作 GMR 论文），本页集中记录，便于后续修订。

## 核心机制与阅读坐标

```mermaid
flowchart LR
  A["训练与跟踪<br/>SuperMimic · BlinkMimic"] --> B["身体对应与接触保持<br/>GMR · UMR · OmniRetarget · CoRe · VICAR"]
  B --> C["动力学重定向<br/>KDMR · SPARK · DynaRetarget · DSMS"]
  C --> D["执行反馈与数据学习<br/>S3 · ReActor · MimicX · NMR · FRDV"]
  D -. "执行结果反馈给参考生成" .-> B
```

“早期摘录”沿用[公众号归档](../../sources/blogs/wechat_yuanxq_retargeting_general_tracking_2026-11-05.md)的选题和分组，未补读该篇转载。核对列链接到每项研究的一手资料记录。代码状态以各次记录时间为准。

### 一、训练与跟踪

| 方法 | 节点 | arXiv | 早期摘录 | 资料核对 |
|---|---|---|---|---|
| SuperMimic | [paper-supermimic](../entities/paper-supermimic.md) | 2610.28480 | 用可微世界模型把跟踪训练成本压下去 | 标题、作者、2026-10-20 与摘要页一致；它是跟踪训练方法，不是重定向；官方项目页 2026-11-05 仍无代码链接，已有仓库均为社区实现 [依据](../../sources/papers/supermimic_arxiv_2610_28480.md) |
| BlinkMimic | [blinkmimic](../entities/blinkmimic.md) | 2611.16422 | 40 段 G1 动作约三分钟 | 11 月 5 日摘录时仅有仓库，后续论文 v1 报告单张 RTX 4090、40 段 LAFAN1、3 个随机种子，首次回报达 0.82 平均 2.94 分钟，连续三个检查点均无失败片段需 3.38 分钟 [依据](../../sources/papers/blinkmimic_arxiv_2611_16422.md) |

- 文章把二者并列为「同一路线」：SuperMimic 论文主实验是 BONES-SEED 大规模动作库，BlinkMimic 的 40 段 LAFAN1 是另一个、小得多的设置，三分钟不能与 SuperMimic 论文的 3 小时直接比较。

### 二、身体对应与接触保持

| 方法 | 节点 | arXiv | 早期摘录 | 资料核对 |
|---|---|---|---|---|
| GMR | [motion-retargeting-gmr](../methods/motion-retargeting-gmr.md) | 2510.02252 | 比例适配改善身体对应 | 论文是 *Retargeting Matters*；代码里确有按人体比例缩放目标再用 mink 解 IK，归类基本准确。库内页原把 2505.02833（实为 TWIST）当 GMR 论文，已更正；该页没有「GMR 本体」专用的论文实体页，节点为方法页 [依据](../../sources/papers/gmr_retargeting_matters_reading_motion_retargeting_arxiv_2510_02252.md) |
| UMR | [paper-umr-unified-motion-retargeting](../entities/paper-umr-unified-motion-retargeting.md) | 2609.02134 | 表面稠密对应 | 题目为「Learned Point Cloud Correspondence」，页面写的是规范 T-pose 稠密点云对应加约束表面匹配，与文章「表面对应」一致 [依据](../../sources/papers/umr_unified_motion_retargeting_arxiv_2609_02134.md) |
| OmniRetarget | [paper-hrl-stack-03-omniretarget](../entities/paper-hrl-stack-03-omniretarget.md) | 2509.26633 | 交互网格保持身体、物体、地形关系 | 与页面一致（interaction mesh + 序贯 SOCP）；数据子集见 [omniretarget-dataset](../entities/omniretarget-dataset.md) [依据](../../sources/papers/omniretarget_reading_arxiv_2509_26633_or3.md) |
| CoRe | [paper-core](../entities/paper-core.md) | Humanoids 2025 | 脚地接触与动作修正 | 官方项目页明确区分接触精炼和后续强化学习。Code 链接指向 [RIMKit](../../sources/repos/rimkit-core-2026-12.md)，另见同团队 [RMR](../entities/paper-rmr.md) [依据](../../sources/sites/core-page.md) |
| VICAR | [paper-vicar-contact-aware-video-imitation](../entities/paper-vicar-contact-aware-video-imitation.md) | 2610.13079 | 接触位姿、运动速度、碰撞间距 | 与论文页一致；官方仓库只含项目网站与轨迹回放，训练代码在外部 checkout [依据](../../sources/papers/health-rank500-391-vicar-contact-aware-video-imitation.md) |

- 归类提示：文章把 GMR、UMR 放在「身体对应」，把 OmniRetarget、CoRe、VICAR 放在「接触保持」；但 UMR 论文的对照基线包含接触任务上的 OmniRetarget，OmniRetarget 也含约束求解，边界并不严格。

### 三、动力学重定向

| 方法 | 节点 | arXiv | 早期摘录 | 资料核对 |
|---|---|---|---|---|
| KDMR | [paper-kdmr](../entities/paper-kdmr.md) | 2603.09956 | 把状态、接触、驱动约束纳入轨迹求解 | 页面：用同步 GRF 推断 heel–toe 接触日程再做多接触全身轨迹优化；宣称发表时开源，截至核对无官方代码 [依据](../../sources/papers/kdmr_arxiv_2603_09956.md) |
| SPARK | [paper-spark-skeleton-aligned-retargeting](../entities/paper-spark-skeleton-aligned-retargeting.md) | 2603.11480 | 同上 | 指 *Skeleton-Parameter Aligned Retargeting*；库内另有 [paper-notebook-spark](../entities/paper-notebook-spark.md)（arXiv 2502.03132，*Safe Protective and Assistive Robot Kit*）是**同名不同篇**，与本文无关；项目页无代码 [依据](../../sources/papers/spark_skeleton_aligned_retargeting_arxiv_2603_11480.md) |
| DynaRetarget | [paper-notebook-dynaretarget-dynamically-feasible-retargeting-us](../entities/paper-notebook-dynaretarget-dynamically-feasible-retargeting-us.md) | 2602.06827 | 逐步扩大优化时间范围，前面动作随后续结果调整 | 对应其增量 SBTO；官方仓库 Atarilab/sbto 只含 SBTO 阶段，不含 IK 前端与 PPO 训练 [依据](../../sources/papers/dynaretarget_arxiv_2602_06827.md) |
| Shooting for Contact（DSMS） | [paper-shooting-for-contact](../entities/paper-shooting-for-contact.md) | 2608.03116 | 把长动作拆成多个仿真片段，要求片段衔接再共同优化 | 对应多重打靶；方法细节另见 [DSMS 方法页](../methods/dsms-contact-implicit-multiple-shooting.md)（与论文页是同一项目的两个页面） [依据](../../sources/papers/shooting_for_contact_arxiv_2608_03116.md) |

### 四、执行反馈与数据学习

| 方法 | 节点 | arXiv | 早期摘录 | 资料核对 |
|---|---|---|---|---|
| S³ | [paper-sample-simulate-select](../entities/paper-sample-simulate-select.md) | 2609.26420 | 多候选 + 同一控制器执行择优，用于文本生成动作 | 与页面一致；它是零训练的「采样—仿真—选择」，不修改动作本身；代码未开源 [依据](../../sources/papers/inbound200-20261212-270-paper-sample-simulate-select.md) |
| ReActor | [reactor-physics-aware-motion-retargeting](../methods/reactor-physics-aware-motion-retargeting.md) | 2605.06593 | 联合优化参考参数与策略 | 摘要页一致（双层优化，上层改参考形态、下层 RL 跟踪）；未找到官方代码；节点为方法页 [依据](../../sources/papers/reactor_rl_physics_aware_motion_retargeting.md) |
| MimicX | [paper-mimicx](../entities/paper-mimicx.md) | 2610.09055 | 利用执行误差调整监督与课程 | 页面一致（调整 tracking objective 与 reset curriculum）；它的输入是视频重建动作，不是传统动捕重定向；另有同名前缀的 handmimicx 是不同论文 [依据](../../sources/papers/next-inbound-health-20261212-238.md) |
| NMR | [neural-motion-retargeting-nmr](../methods/neural-motion-retargeting-nmr.md) | 2603.22201 | 物理修正后的动作与人体动作配对训练重定向模型 | 与 CEPR 数据管线一致，论文称约 3 万对；官方仓库仅发布推理代码与 checkpoint，数据集与训练代码未发布 [依据](../../sources/papers/neural_motion_retargeting_nmr.md) |
| FRDV | [paper-fast-motion-retargeting-pipeline-humanoid](../entities/paper-fast-motion-retargeting-pipeline-humanoid.md) | 2610.28470 | 快速运动学 + 接触隐式控制优化 | 论文题为 *Fast Motion Retargeting Pipeline for Scalable Humanoid Robot Learning*；FRDV 是仓库 / 项目页简称（Fast Retargeting with Dynamics Validation）。库内页原写「无代码仓库」，实际项目页链到 DARoSLab/FRDV，且 README 说只发布运动学部分、动力学验证未发布，已更正 [依据](../../sources/papers/fast-motion-retargeting-pipeline-humanoid_arxiv_2610_28470.md) |

- 文章说「FRDV 展示了几何初值 + 动力学反馈的组合」；按官方仓库现状，公开可运行的只有运动学一半，反馈那一半只能依据论文判断。

## 工程实践

1. 固定本体与动作片段，先对齐关键点、骨长比例与关节范围。保留尚未做接触修正的参考轨迹作为对照。
2. 用同一个跟踪器执行两套参考，记录支撑期脚滑、穿透与自碰。CoRe 还要求不跌倒并完成至少 90% 的动作时长，行走与复杂自碰组分别为 73.3% 和 66.7%。
3. 更换跟踪器时冻结参考轨迹，另报达到同一验收条件所需的训练时间。这样能区分参考变容易与跟踪算法变快。

## 局限

- BlinkMimic 的耗时是作者在特定硬件上的报告，没有在本地复现。训练时长和动作成功率不能放在同一列排序。
- CoRe 取自作者项目页全文与软件记录，未取得 IEEE 论文全文。网页仓库与软件仓库分开维护，`v0.1.0` 标签在后者。
- NMR 的网络细节在 README 与论文中描述粒度不同，未逐层对照，不据名称推断等价。

## 推荐继续阅读

沿[重定向流程](../concepts/motion-retargeting-pipeline.md)核对几何和接触，再到[BeyondMimic](../methods/beyondmimic.md)查看下游跟踪。

## 关联页面

- [Motion Retargeting](../concepts/motion-retargeting.md)
- [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md)
- [重定向总览 Hub](./hub-motion-retargeting.md)
- [BeyondMimic](../methods/beyondmimic.md)
- [SONIC](../entities/nvidia-sonic.md)
- [InstantTrack](../entities/instanttrack.md)
- [SBTO](../entities/sbto.md)
- [holosoma](../entities/holosoma.md)

## 参考来源

- [微信公众号来源归档](../../sources/blogs/wechat_yuanxq_retargeting_general_tracking_2026-11-05.md)
- [GMR 技术报告归档](../../sources/papers/gmr_retargeting_matters_arxiv_2510_02252.md)
- 原文：<https://mp.weixin.qq.com/s/LAjf3Tuk4LqLWlRU955Yhg>
- 每行的“依据”分别链接 15 篇论文的通读记录及 [CoRe 官方项目页](../../sources/sites/core-page.md)。
