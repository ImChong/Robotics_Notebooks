---
type: overview
tags: [survey, humanoid, quadruped, legged-robot, senlanke]
status: complete
updated: 2026-12-22
related:
  - ../tasks/locomotion.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
original:
  - ../../sources/papers/health-next500-431-networked-humanoid-intelligence-survey.md
  - ../../sources/papers/health-next200-143-zero-hlm.md
  - ../../sources/papers/inbound-next200-099-paper-flore.md
  - ../../sources/papers/stochastic-motion-tokenization-humanoid-wbc_arxiv_2610_36452.md
  - ../../sources/papers/next500-20261212-rank-243.md
  - ../../sources/papers/reach-humanoid-crawling-confined-space_arxiv_2610_36546.md
  - ../../sources/papers/humimic-human-humanoid-interaction-video_arxiv_2610_36615.md
  - ../../sources/papers/last500-20261212-rank-336.md
  - ../../sources/papers/last500-20261212-0092-paper-activealign-egocentric-active-perception.md
  - ../../sources/papers/wrist-target-joint-limit-humanoid-arm-retargeting_arxiv_2610_37801.md
  - ../../sources/papers/forge-humanoid-reduced-order-reference_arxiv_2610_37974.md
  - ../../sources/papers/metatron-promptable-whole-body-execution_arxiv_2610_38027.md
  - ../../sources/papers/inbound-health-200-r189-paper-catch-it-all.md
  - ../../sources/papers/health-rank500-365-sonic-k1.md
  - ../../sources/papers/last500-20261212-rank-345.md
  - ../../sources/papers/next500-inbound-health-20261212-203.md
  - ../../sources/papers/linkage-driven-humanoid-dexterous-hand_arxiv_2610_36789.md
  - ../../sources/papers/continuous-time-safe-planning-agile-quadrupeds_arxiv_2610_35670.md
  - ../../sources/papers/trainable-cpg-quadruped-locomotion_arxiv_2610_36537.md
  - ../../sources/papers/camera-to-quadruped-pose-estimation_arxiv_2610_36599.md
  - ../../sources/papers/last500-inbound-health-20261212-165.md
  - ../../sources/papers/inbound-next200-095-paper-elevate.md
  - ../../sources/papers/raibo-wagon-legged-towing-navigation_arxiv_2610_39267.md
  - ../../sources/papers/llm-guided-planar-loco-manipulation-quadruped_arxiv_2610_40248.md
  - ../../sources/papers/unsupervised-environment-design-quadruped-benchmark_arxiv_2610_40364.md
  - ../../sources/papers/musbric-pneumatic-muscle-bricks_arxiv_2610_40285.md
  - ../../sources/papers/next500-inbound-health-20261212-208.md
  - ../../sources/papers/next500-20261212-rank-311.md
  - ../../sources/papers/lunar-monoped-bilevel-codesign_arxiv_2610_37199.md
  - ../../sources/papers/next500-20261212-rank-337.md
  - ../../sources/papers/tacos_arxiv_2610_37806.md
  - ../../sources/papers/echo-visual-rl-off-policy-experience_arxiv_2610_37865.md
  - ../../sources/papers/health-next500-449-omniquad-wheeled-legged-omnidirectional.md
sources:
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md
summary: "senlanke 具身运控lab 10-26–10-30 人形/四足周报：33 条论文条目，每条对应唯一 arXiv 详情节点（新建 23 / 复用 10）。"
---

# senlanke 周报索引：10-26–10-30 人形/四足（33 篇）

> **本页定位**：为 [【10.26-10.30前沿论文动态】人形／四足33篇](https://mp.weixin.qq.com/s/eNLudfSs4fI_9YEiBojtJQ) 提供按周报分栏组织的 **33 个条目 → 唯一 arXiv 详情节点**索引。★ 为周报标注的重点论文。

## 一句话定义

本期把 33 篇论文按机器人类型分组，重点比较协作任务、技能串联与运动跟踪的不同评测指标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |
| MPC | Model Predictive Control | 模型预测控制 |
| LiDAR | Light Detection and Ranging | 激光雷达 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |

## 为什么重要

远端协作、技能组合和接触控制都可能提高任务完成率，但各自要付出的代价不同。

## 论文索引

### 人形机器人（17）

| # | 论文节点 | arXiv | 状态 | 原文记录 |
|---|----------|-------|------|---|
| 1 | [Networked Humanoid Intelligence：网络化人形智能：通信、协调、协作与社会交互](../entities/paper-networked-humanoid-intelligence-survey.md) | [2610.34740](https://arxiv.org/abs/2610.34740) | 新建 | [核对](../../sources/papers/health-next500-431-networked-humanoid-intelligence-survey.md) |
| 2 | [Zero-HLM：无需真机示范的人形移动操作](../entities/paper-zero-hlm.md) | [2610.35075](https://arxiv.org/abs/2610.35075) | 复用 | [核对](../../sources/papers/health-next200-143-zero-hlm.md) |
| 3 | [FLoRe（arXiv:2610.35862）](../entities/paper-flore.md) | [2610.35862](https://arxiv.org/abs/2610.35862) | 复用 | [核对](../../sources/papers/inbound-next200-099-paper-flore.md) |
| 4 | [随机动作标记化全身控制：基于随机动作标记化的人形全身控制](../entities/paper-stochastic-motion-tokenization-humanoid-wbc.md) | [2610.36452](https://arxiv.org/abs/2610.36452) | 新建 | [核对](../../sources/papers/stochastic-motion-tokenization-humanoid-wbc_arxiv_2610_36452.md) |
| 5 | [GRAFT：面向基础跟踪器的几何感知残差适配](../entities/paper-graft.md) ★ | [2610.36507](https://arxiv.org/abs/2610.36507) | 复用 | [核对](../../sources/papers/next500-20261212-rank-243.md) |
| 6 | [REACH：面向可适应狭窄空间穿越的分层强化学习人形爬行框架](../entities/paper-reach-humanoid-crawling-confined-space.md) ★ | [2610.36546](https://arxiv.org/abs/2610.36546) | 新建 | [核对](../../sources/papers/reach-humanoid-crawling-confined-space_arxiv_2610_36546.md) |
| 7 | [HumiMimic：从自然场景视频迁移人类—人形交互行为](../entities/paper-humimic-human-humanoid-interaction-video.md) | [2610.36615](https://arxiv.org/abs/2610.36615) | 新建 | [核对](../../sources/papers/humimic-human-humanoid-interaction-video_arxiv_2610_36615.md) |
| 8 | [HC2Robot：基于超连接 Transformer 与预测前瞻的人形多地形跑酷](../entities/paper-hc2robot-humanoid-parkour.md) ★ | [2610.36825](https://arxiv.org/abs/2610.36825) | 新建 | [核对](../../sources/papers/last500-20261212-rank-336.md) |
| 9 | [ActiveAlign（主动感知）：ActiveAlign：通过主动感知对齐第一视角机器人操作](../entities/paper-activealign-egocentric-active-perception.md) | [2610.36859](https://arxiv.org/abs/2610.36859) | 新建 | [核对](../../sources/papers/last500-20261212-0092-paper-activealign-egocentric-active-perception.md) |
| 10 | [腕目标与关节限位实证：人形手臂重定向中腕部目标构造与关节限位的实证研究](../entities/paper-wrist-target-joint-limit-humanoid-arm-retargeting.md) | [2610.37801](https://arxiv.org/abs/2610.37801) | 新建 | [核对](../../sources/papers/wrist-target-joint-limit-humanoid-arm-retargeting_arxiv_2610_37801.md) |
| 11 | [FORGE：面向敏捷人形运动的在线可行降阶参考生成与全身执行](../entities/paper-forge-humanoid-reduced-order-reference.md) | [2610.37974](https://arxiv.org/abs/2610.37974) | 新建 | [核对](../../sources/papers/forge-humanoid-reduced-order-reference_arxiv_2610_37974.md) |
| 12 | [METATRON：可提示的人形全身动作执行层](../entities/paper-metatron-promptable-whole-body-execution.md) | [2610.38027](https://arxiv.org/abs/2610.38027) | 新建 | [核对](../../sources/papers/metatron-promptable-whole-body-execution_arxiv_2610_38027.md) |
| 13 | [Catch It All（arXiv:2610.39044）](../entities/paper-catch-it-all.md) | [2610.39044](https://arxiv.org/abs/2610.39044) | 复用 | [核对](../../sources/papers/inbound-health-200-r189-paper-catch-it-all.md) |
| 14 | [SONIC-K1（arXiv:2610.39327）](../entities/paper-sonic-k1.md) | [2610.39327](https://arxiv.org/abs/2610.39327) | 复用 | [核对](../../sources/papers/health-rank500-365-sonic-k1.md) |
| 15 | [Humanoid Dodgeball：人形躲避球：快速动态障碍规避动作学习](../entities/paper-humanoid-dodgeball-dynamic-obstacle-avoidance.md) | [2610.40003](https://arxiv.org/abs/2610.40003) | 新建 | [核对](../../sources/papers/last500-20261212-rank-345.md) |
| 16 | [DEX-PHD：面向多模态数据采集的便携式灵巧手持设备](../entities/paper-dex-phd-handheld-data-collection.md) | [2610.35462](https://arxiv.org/abs/2610.35462) | 新建 | [核对](../../sources/papers/next500-inbound-health-20261212-203.md) |
| 17 | [连杆驱动人形灵巧手：基于连杆驱动的全关节人形灵巧手](../entities/paper-linkage-driven-humanoid-dexterous-hand.md) | [2610.36789](https://arxiv.org/abs/2610.36789) | 新建 | [核对](../../sources/papers/linkage-driven-humanoid-dexterous-hand_arxiv_2610_36789.md) |
### 四足机器人（9）

| # | 论文节点 | arXiv | 状态 | 原文记录 |
|---|----------|-------|------|---|
| 1 | [连续时间安全规划控制：面向敏捷四足机器人的连续时间安全规划与控制](../entities/paper-continuous-time-safe-planning-agile-quadrupeds.md) | [2610.35670](https://arxiv.org/abs/2610.35670) | 新建 | [核对](../../sources/papers/continuous-time-safe-planning-agile-quadrupeds_arxiv_2610_35670.md) |
| 2 | [面向四足运动的可训练中央模式发生器框架](../entities/paper-trainable-cpg-quadruped-locomotion.md) | [2610.36537](https://arxiv.org/abs/2610.36537) | 新建 | [核对](../../sources/papers/trainable-cpg-quadruped-locomotion_arxiv_2610_36537.md) |
| 3 | [相机到四足位姿估计：基于序列图像的外部相机—四足机器人姿态估计](../entities/paper-camera-to-quadruped-pose-estimation.md) | [2610.36599](https://arxiv.org/abs/2610.36599) | 新建 | [核对](../../sources/papers/camera-to-quadruped-pose-estimation_arxiv_2610_36599.md) |
| 4 | [黑箱策略传感器诊断修复：黑盒机器人策略失效时：基于透明代理的在线传感器诊断与修复](../entities/paper-blackbox-policy-sensor-diagnosis-repair.md) | [2610.36852](https://arxiv.org/abs/2610.36852) | 新建 | [核对](../../sources/papers/last500-inbound-health-20261212-165.md) |
| 5 | [ELEVATE（arXiv:2610.38388）](../entities/paper-elevate.md) ★ | [2610.38388](https://arxiv.org/abs/2610.38388) | 复用 | [核对](../../sources/papers/inbound-next200-095-paper-elevate.md) |
| 6 | [RAIBO-Wagon：四足机器人牵引货车的实时导航系统](../entities/paper-raibo-wagon-legged-towing-navigation.md) | [2610.39267](https://arxiv.org/abs/2610.39267) | 新建 | [核对](../../sources/papers/raibo-wagon-legged-towing-navigation_arxiv_2610_39267.md) |
| 7 | [LLM 引导平面移动操作：大语言模型引导的四足平面移动操作](../entities/paper-llm-guided-planar-loco-manipulation-quadruped.md) | [2610.40248](https://arxiv.org/abs/2610.40248) | 新建 | [核对](../../sources/papers/llm-guided-planar-loco-manipulation-quadruped_arxiv_2610_40248.md) |
| 8 | [究竟是课程有效，还是起点简单？四足无监督环境设计基准](../entities/paper-unsupervised-environment-design-quadruped-benchmark.md) ★ | [2610.40364](https://arxiv.org/abs/2610.40364) | 新建 | [核对](../../sources/papers/unsupervised-environment-design-quadruped-benchmark_arxiv_2610_40364.md) |
| 9 | [MUSBRIC：用于可重构肌肉骨骼机器人的乐高兼容气动肌肉模块](../entities/paper-musbric-pneumatic-muscle-bricks.md) | [2610.40285](https://arxiv.org/abs/2610.40285) | 新建 | [核对](../../sources/papers/musbric-pneumatic-muscle-bricks_arxiv_2610_40285.md) |
### 轮足与通用腿式机器人（7）

| # | 论文节点 | arXiv | 状态 | 原文记录 |
|---|----------|-------|------|---|
| 1 | [Differentiable Contact Legged（arXiv:2610.35852）](../entities/paper-differentiable-contact-legged.md) ★ | [2610.35852](https://arxiv.org/abs/2610.35852) | 复用 | [核对](../../sources/papers/next500-inbound-health-20261212-208.md) |
| 2 | [阶段条件策略优化：多阶段移动操作](../entities/paper-phase-conditioned-loco-manipulation.md) | [2610.36270](https://arxiv.org/abs/2610.36270) | 复用 | [核对](../../sources/papers/next500-20261212-rank-311.md) |
| 3 | [月球单足协同设计：面向月球单足机器人二维跳跃与着陆的双层协同设计](../entities/paper-lunar-monoped-bilevel-codesign.md) | [2610.37199](https://arxiv.org/abs/2610.37199) | 新建 | [核对](../../sources/papers/lunar-monoped-bilevel-codesign_arxiv_2610_37199.md) |
| 4 | [RememberWhereYouWalk（arXiv:2610.37203）](../entities/paper-rememberwhereyouwalk.md) | [2610.37203](https://arxiv.org/abs/2610.37203) | 复用 | [核对](../../sources/papers/next500-20261212-rank-337.md) |
| 5 | [TACOS（arXiv:2610.37806）](../entities/paper-tacos.md) ★ | [2610.37806](https://arxiv.org/abs/2610.37806) | 复用 | [核对](../../sources/papers/tacos_arxiv_2610_37806.md) |
| 6 | [Echo（离策略视觉 RL）：Echo：利用离策略经验扩展视觉强化学习](../entities/paper-echo-visual-rl-off-policy-experience.md) ★ | [2610.37865](https://arxiv.org/abs/2610.37865) | 新建 | [核对](../../sources/papers/echo-visual-rl-off-policy-experience_arxiv_2610_37865.md) |
| 7 | [OmniQuad：采用全向轮的轮腿混合机器人](../entities/paper-omniquad-wheeled-legged-omnidirectional.md) ★ | [2610.38502](https://arxiv.org/abs/2610.38502) | 新建 | [核对](../../sources/papers/health-next500-449-omniquad-wheeled-legged-omnidirectional.md) |

## 流程总览

```mermaid
flowchart LR
    Hub["senlanke 10-26–10-30 人形/四足周报 (33 篇)"]
    Hub --> H["人形机器人 (17 篇)"]
    Hub --> Q["四足机器人 (9 篇)"]
    Hub --> WL["轮足与通用腿式机器人 (7 篇)"]
    H --> H1["全身控制与跟踪: MAPO/FLoRe, GRAFT, FORGE, METATRON, SONIC-K1"]
    H --> H2["移动操作与交互: Zero-HLM, HumiMimic, ActiveAlign, DEX-PHD"]
    H --> H3["高动态与灵巧手: REACH, HC2Robot, Humanoid Dodgeball, 连杆灵巧手"]
    Q --> Q1["运动与安全控制: 连续时间安全规划, 可训练 CPG, RAIBO-Wagon"]
    Q --> Q2["感知诊断与环境设计: 位姿估计, 传感器修复, UED 基准, MUSBRIC"]
    WL --> WL1["接触建模与协同设计: Differentiable Contact, 月球单足, OmniQuad"]
    WL --> WL2["记忆与视觉 RL: RememberWhereYouWalk, TACOS, Echo"]
    H1 --> Sink["唯一 arXiv 详情节点 (新建 23 / 复用 10)"]
    Q1 --> Sink
    WL1 --> Sink
```

## 工程实践

以 FLoRe 表 I 为例，留出集上手端力误差为 1.05 N，对照为 7.89 N。全局根部误差却是 0.374 m 对 0.317 m。把末端和根部同时画在同一段轨迹的时间轴上，检查偏差发生在哪个动作阶段。

## 局限与边界

Zero-HLM 的模拟器技能诊断和真机共同训练评测分母不同。单个技能执行成功，仍需检查多技能衔接和整段任务成功。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

周报用于确定选题和分组。索引中各篇的「原文记录」链接指向本库已通读的论文归档，版本、图表位置和适用条件见对应记录。

- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md)
- [原文链接](https://mp.weixin.qq.com/s/eNLudfSs4fI_9YEiBojtJQ)


## 推荐继续阅读

- [人形机器人移动](../tasks/humanoid-locomotion.md) · [强化学习](../methods/reinforcement-learning.md)
