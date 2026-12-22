---
type: overview
tags: [survey, humanoid, quadruped, manipulation, vla, wam, senlanke]
status: complete
updated: 2026-12-22
related:
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/footquery_arxiv_2609_21447.md
  - ../../sources/papers/redact-robust-perceptive-locomotion_arxiv_2609_25450.md
  - ../../sources/papers/echo-in-the-steps_arxiv_2609_28960.md
  - ../../sources/papers/strider-multi-gait-loco-manip_arxiv_2609_23483.md
  - ../../sources/papers/next500-20261212-rank-317.md
  - ../../sources/papers/unipoint-sensor-fusion-locomotion_arxiv_2609_23666.md
  - ../../sources/papers/health-next200-104-hotice.md
  - ../../sources/papers/next500-20261212-rank-253.md
  - ../../sources/papers/dcrr_arxiv_2609_21467.md
  - ../../sources/papers/health-next500-387-limbo-barrier-objectives-wbc.md
  - ../../sources/papers/whole-body-umi-realtime-motion_arxiv_2609_22829.md
  - ../../sources/papers/health-next500-456-opt2vla-force-aware-humanoid.md
  - ../../sources/papers/smoothness-constraint-locomotion_arxiv_2609_24552.md
  - ../../sources/papers/predactor_arxiv_2609_24840.md
  - ../../sources/papers/next500-inbound-health-20261212-178.md
  - ../../sources/papers/frames-failure-recovery-loco-manip_arxiv_2609_22538.md
  - ../../sources/papers/primo-human-motion-odometry_arxiv_2609_23610.md
  - ../../sources/papers/health-next200-113-mate-virtual-teleop.md
  - ../../sources/papers/inbound200-20261212-270-paper-sample-simulate-select.md
  - ../../sources/papers/banana-kick-humanoid-soccer_arxiv_2609_27269.md
  - ../../sources/papers/inbound-health-200-r197-paper-davis-humanoid-soccer.md
  - ../../sources/papers/next500-inbound-health-20261212-228.md
  - ../../sources/papers/next-inbound-health-20261212-224.md
  - ../../sources/papers/runway-expressive-locomotion_arxiv_2609_27003.md
  - ../../sources/papers/emopose-emotion-gesture_arxiv_2609_23414.md
  - ../../sources/papers/tactilestep_arxiv_2609_28959.md
  - ../../sources/papers/saber-semantic-affordance-legged_arxiv_2609_21572.md
  - ../../sources/papers/duty-factor-quadruped-robustness_arxiv_2609_22073.md
  - ../../sources/papers/next-inbound-health-20261212-237.md
  - ../../sources/papers/last500-20261212-592.md
  - ../../sources/papers/streaming_rl_continual_robotics_arxiv_2609_28807.md
  - ../../sources/papers/last500-20261212-rank-291.md
  - ../../sources/papers/next500-20261212-rank-299.md
  - ../../sources/papers/when-to-waddle-biped-friction_arxiv_2609_21185.md
  - ../../sources/papers/spiderbot-hexapod-open-source_arxiv_2609_26989.md
  - ../../sources/papers/me-u0_arxiv_2609_25627.md
  - ../../sources/papers/health-rank500-354-safeloop-vla-rollback.md
  - ../../sources/papers/last500-20261212-rank-361.md
  - ../../sources/papers/core-wam-tracedelta_arxiv_2609_27314.md
  - ../../sources/papers/ranked-health-20261212-173.md
  - ../../sources/papers/health-rank500-396-world-action-agent-rehearsal.md
  - ../../sources/papers/health-rank500-351-routelt.md
  - ../../sources/papers/last500-inbound-health-20261212-183.md
  - ../../sources/papers/last500-20261212-rank-364.md
  - ../../sources/papers/next500-inbound-health-20261212-179.md
  - ../../sources/papers/next500-inbound-health-20261212-182.md
  - ../../sources/papers/glotouch-haptic-grasping_arxiv_2609_27695.md
  - ../../sources/papers/health-rank500-393-watch-recall-act-concurrent-streams.md
sources:
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md
summary: "senlanke 具身运控lab 2026-09-21–25 双周更：腿式 35 + 操作 15；48 唯一 arXiv 节点（2 篇跨栏共用）。"
---

# senlanke 周更论文索引（2026-09-21–25）

> **本页定位**：为双周更提供 **48 个唯一 arXiv 详情节点**索引（35+15 行映射，Opt2VLA/Brace 不重复造页）。

## 一句话定义

本周覆盖 **感知落脚/Teacher–Student、WAM 频率解耦与 TraceDelta、VLA 安全回滚与力感知人形、双臂扩散与常开记忆** 等主线；读法：**按 arXiv 进唯一 `paper-*` 节点**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作 |
| WAM | World Action Model | 世界–动作联合建模 |
| WBC | Whole-Body Control | 全身控制 |
| RL | Reinforcement Learning | 强化学习 |
| TS | Teacher–Student | 特权–观测蒸馏 |

## 为什么重要

同一项全身操作工作可能同时出现在行走栏和操作栏。保留两种任务入口，统计研究数量时按论文标识去重。

## 腿式 / 人形 / 四足（35）

| 简称 | 节点 | 原文记录 |
|------|------|---|
| FootQuery ★ | [../entities/paper-footquery-perceptive-humanoid-locomotion](../entities/paper-footquery-perceptive-humanoid-locomotion.md) | [2609.21447](../../sources/papers/footquery_arxiv_2609_21447.md) |
| REDACT ★ | [../entities/paper-redact-robust-perceptive-locomotion](../entities/paper-redact-robust-perceptive-locomotion.md) | [2609.25450](../../sources/papers/redact-robust-perceptive-locomotion_arxiv_2609_25450.md) |
| Echo in the Steps ★ | [../entities/paper-echo-in-the-steps](../entities/paper-echo-in-the-steps.md) | [2609.28960](../../sources/papers/echo-in-the-steps_arxiv_2609_28960.md) |
| STRIDER ★ | [../entities/paper-strider-multi-gait-loco-manip](../entities/paper-strider-multi-gait-loco-manip.md) | [2609.23483](../../sources/papers/strider-multi-gait-loco-manip_arxiv_2609_23483.md) |
| PLAT ★ | [../entities/paper-plat-sparse-keyframe-tracking](../entities/paper-plat-sparse-keyframe-tracking.md) | [2609.25754](../../sources/papers/next500-20261212-rank-317.md) |
| UniPoint ★ | [../entities/paper-unipoint-sensor-fusion-locomotion](../entities/paper-unipoint-sensor-fusion-locomotion.md) | [2609.23666](../../sources/papers/unipoint-sensor-fusion-locomotion_arxiv_2609_23666.md) |
| HOTICE | [../entities/paper-hotice](../entities/paper-hotice.md) | [2609.25363](../../sources/papers/health-next200-104-hotice.md) |
| HIGenNTO | [../entities/paper-higennto-noise-space-optimization](../entities/paper-higennto-noise-space-optimization.md) | [2609.22611](../../sources/papers/next500-20261212-rank-253.md) |
| 距离条件运输 | [../entities/paper-dcrr-distance-conditioned-humanoid-transport](../entities/paper-dcrr-distance-conditioned-humanoid-transport.md) | [2609.21467](../../sources/papers/dcrr_arxiv_2609_21467.md) |
| LIMBO | [../entities/paper-limbo-barrier-objectives-wbc](../entities/paper-limbo-barrier-objectives-wbc.md) | [2609.22075](../../sources/papers/health-next500-387-limbo-barrier-objectives-wbc.md) |
| Whole-Body UMI | [../entities/paper-whole-body-umi-realtime-motion](../entities/paper-whole-body-umi-realtime-motion.md) | [2609.22829](../../sources/papers/whole-body-umi-realtime-motion_arxiv_2609_22829.md) |
| Opt2VLA | [../entities/paper-opt2vla-force-aware-humanoid](../entities/paper-opt2vla-force-aware-humanoid.md) | [2609.23968](../../sources/papers/health-next500-456-opt2vla-force-aware-humanoid.md) |
| DeCap 平滑 | [../entities/paper-smoothness-constraint-locomotion](../entities/paper-smoothness-constraint-locomotion.md) | [2609.24552](../../sources/papers/smoothness-constraint-locomotion_arxiv_2609_24552.md) |
| PredActor | [../entities/paper-predactor](../entities/paper-predactor.md) | [2609.24840](../../sources/papers/predactor_arxiv_2609_24840.md) |
| Brace Yourself | [../entities/paper-brace-yourself-environmental-bracing](../entities/paper-brace-yourself-environmental-bracing.md) | [2609.25486](../../sources/papers/next500-inbound-health-20261212-178.md) |
| FRAMES | [../entities/paper-frames-failure-recovery-loco-manip](../entities/paper-frames-failure-recovery-loco-manip.md) | [2609.22538](../../sources/papers/frames-failure-recovery-loco-manip_arxiv_2609_22538.md) |
| PRIMO | [../entities/paper-primo-human-motion-odometry](../entities/paper-primo-human-motion-odometry.md) | [2609.23610](../../sources/papers/primo-human-motion-odometry_arxiv_2609_23610.md) |
| MATE | [../entities/paper-mate-virtual-teleop](../entities/paper-mate-virtual-teleop.md) | [2609.26520](../../sources/papers/health-next200-113-mate-virtual-teleop.md) |
| Sample Simulate Select | [../entities/paper-sample-simulate-select](../entities/paper-sample-simulate-select.md) | [2609.26420](../../sources/papers/inbound200-20261212-270-paper-sample-simulate-select.md) |
| Banana Kick | [../entities/paper-banana-kick-humanoid-soccer](../entities/paper-banana-kick-humanoid-soccer.md) | [2609.27269](../../sources/papers/banana-kick-humanoid-soccer_arxiv_2609_27269.md) |
| DAVIS | [../entities/paper-davis-humanoid-soccer](../entities/paper-davis-humanoid-soccer.md) | [2609.28175](../../sources/papers/inbound-health-200-r197-paper-davis-humanoid-soccer.md) |
| ForgetMimic | [../entities/paper-forgetmimic](../entities/paper-forgetmimic.md) | [2609.28378](../../sources/papers/next500-inbound-health-20261212-228.md) |
| 果蝇 RNN | [../entities/paper-humanoid-fly-inspired-rnn](../entities/paper-humanoid-fly-inspired-rnn.md) | [2609.27001](../../sources/papers/next-inbound-health-20261212-224.md) |
| 走秀行走 | [../entities/paper-runway-expressive-locomotion](../entities/paper-runway-expressive-locomotion.md) | [2609.27003](../../sources/papers/runway-expressive-locomotion_arxiv_2609_27003.md) |
| EmoPose | [../entities/paper-emopose-emotion-gesture](../entities/paper-emopose-emotion-gesture.md) | [2609.23414](../../sources/papers/emopose-emotion-gesture_arxiv_2609_23414.md) |
| TactileStep | [../entities/paper-tactilestep](../entities/paper-tactilestep.md) | [2609.28959](../../sources/papers/tactilestep_arxiv_2609_28959.md) |
| SABER ★ | [../entities/paper-saber-semantic-affordance-legged](../entities/paper-saber-semantic-affordance-legged.md) | [2609.21572](../../sources/papers/saber-semantic-affordance-legged_arxiv_2609_21572.md) |
| 占空比 | [../entities/paper-duty-factor-quadruped-robustness](../entities/paper-duty-factor-quadruped-robustness.md) | [2609.22073](../../sources/papers/duty-factor-quadruped-robustness_arxiv_2609_22073.md) |
| MimicAgent | [../entities/paper-mimicagent](../entities/paper-mimicagent.md) | [2609.24145](../../sources/papers/next-inbound-health-20261212-237.md) |
| SG-CPG ★ | [../entities/paper-sg-cpg-actuator-degradation](../entities/paper-sg-cpg-actuator-degradation.md) | [2609.25687](../../sources/papers/last500-20261212-592.md) |
| Streaming RL | [../entities/paper-streaming-rl-continual-robotics](../entities/paper-streaming-rl-continual-robotics.md) | [2609.28807](../../sources/papers/streaming_rl_continual_robotics_arxiv_2609_28807.md) |
| FlyCNS | [../entities/paper-flycns-connectome-communication](../entities/paper-flycns-connectome-communication.md) | [2609.28816](../../sources/papers/last500-20261212-rank-291.md) |
| 在线 Sim2Real | [../entities/paper-online-sim2real-closed-loop-modeling](../entities/paper-online-sim2real-closed-loop-modeling.md) | [2609.28878](../../sources/papers/next500-20261212-rank-299.md) |
| 何时摇摆 | [../entities/paper-when-to-waddle-biped-friction](../entities/paper-when-to-waddle-biped-friction.md) | [2609.21185](../../sources/papers/when-to-waddle-biped-friction_arxiv_2609_21185.md) |
| Spiderbot | [../entities/paper-spiderbot-hexapod-open-source](../entities/paper-spiderbot-hexapod-open-source.md) | [2609.26989](../../sources/papers/spiderbot-hexapod-open-source_arxiv_2609_26989.md) |

## Manipulation（15）

| 简称 | 节点 | 原文记录 |
|------|------|---|
| MachEmbodied-U0 | [../entities/paper-me-u0](../entities/paper-me-u0.md) | [2609.25627](../../sources/papers/me-u0_arxiv_2609_25627.md) |
| SafeLoop | [../entities/paper-safeloop-vla-rollback](../entities/paper-safeloop-vla-rollback.md) | [2609.26313](../../sources/papers/health-rank500-354-safeloop-vla-rollback.md) |
| InternW0 | [../entities/paper-internw0-physical-world-model](../entities/paper-internw0-physical-world-model.md) | [2609.27656](../../sources/papers/last500-20261212-rank-361.md) |
| CoRe-WAM | [../entities/paper-core-wam-tracedelta](../entities/paper-core-wam-tracedelta.md) | [2609.27314](../../sources/papers/core-wam-tracedelta_arxiv_2609_27314.md) |
| PointCast | [../entities/paper-pointcast-point-set-world-model](../entities/paper-pointcast-point-set-world-model.md) | [2609.28393](../../sources/papers/ranked-health-20261212-173.md) |
| World Action Agent | [../entities/paper-world-action-agent-rehearsal](../entities/paper-world-action-agent-rehearsal.md) | [2609.29964](../../sources/papers/health-rank500-396-world-action-agent-rehearsal.md) |
| RouteRLT | [../entities/paper-routelt](../entities/paper-routelt.md) | [2609.26467](../../sources/papers/health-rank500-351-routelt.md) |
| CFM 多任务蒸馏 | [../entities/paper-cfm-multitask-distillation](../entities/paper-cfm-multitask-distillation.md) | [2609.28107](../../sources/papers/last500-inbound-health-20261212-183.md) |
| JAMB | [../entities/paper-jamb-bimanual-diffusion](../entities/paper-jamb-bimanual-diffusion.md) | [2609.25322](../../sources/papers/last500-20261212-rank-364.md) |
| BrickCraft-Duo | [../entities/paper-brickcraft-duo](../entities/paper-brickcraft-duo.md) | [2609.28281](../../sources/papers/next500-inbound-health-20261212-179.md) |
| Cartesian Hand | [../entities/paper-cartesian-hand-linear-fingers](../entities/paper-cartesian-hand-linear-fingers.md) | [2609.25696](../../sources/papers/next500-inbound-health-20261212-182.md) |
| GLoTouch | [../entities/paper-glotouch-haptic-grasping](../entities/paper-glotouch-haptic-grasping.md) | [2609.27695](../../sources/papers/glotouch-haptic-grasping_arxiv_2609_27695.md) |
| Opt2VLA | [../entities/paper-opt2vla-force-aware-humanoid](../entities/paper-opt2vla-force-aware-humanoid.md) | [2609.23968](../../sources/papers/health-next500-456-opt2vla-force-aware-humanoid.md) |
| Brace Yourself | [../entities/paper-brace-yourself-environmental-bracing](../entities/paper-brace-yourself-environmental-bracing.md) | [2609.25486](../../sources/papers/next500-inbound-health-20261212-178.md) |
| Watch Recall Act | [../entities/paper-watch-recall-act-concurrent-streams](../entities/paper-watch-recall-act-concurrent-streams.md) | [2609.28429](../../sources/papers/health-rank500-393-watch-recall-act-concurrent-streams.md) |

## 流程总览

以下按本页已归纳的机制与资料绘制，表示模块或阅读路径关系。

```mermaid
flowchart TD
    N0["9 月 21 至 25 日周更"]
    N1["腿式与人形"]
    N2["Manipulation"]
    N3["跨栏去重"]
    N4["独立 canonical 论文"]
    N5["按任务比较机制"]
    N0 --> N1
    N0 --> N2
    N1 --> N3
    N2 --> N3
    N3 --> N4
    N4 --> N5
```

## 工程实践

读 FootQuery 时按台阶、沟和平台分别记录难度与成功率。对照 REDACT 时，将全部检查点通过与完成路径比例分开，并单列每个真实场景的试验次数。

## 局限与边界

REDACT 表 IV 中两种情形做了 5 次试验，另外两种做了 10 次。未执行的对照应标为缺测。两栏合计 50 行，Opt2VLA 和 Brace 跨栏复用，共 48 篇。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [manipulation](../tasks/manipulation.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [world-action-models](../concepts/world-action-models.md)
- [上一期 9.14–18 索引](./senlanke-weekly-2026-09-14-18-technology-map.md)

## 参考来源

周报用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [人形/四足 35 篇 digest](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
- [Manipulation 15 篇 digest](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-09-21_25.md)

## 推荐继续阅读

- [上一期 9.14–18 索引](./senlanke-weekly-2026-09-14-18-technology-map.md)
