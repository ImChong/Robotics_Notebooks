---
type: entity
project_id: sunday-robotics
project: https://www.sunday.ai/blog
tags:
  - company
  - sunday-robotics
  - home-robot
  - mobile-manipulation
  - foundation-model
  - imitation-learning
  - data-flywheel
  - closed-source
institutions:
  - sunday-robotics
title: 周日机器人（Sunday Robotics）
status: complete
updated: 2026-12-08
related:
  - ./sunday-robotics-act1.md
  - ./sunday-robotics-act2.md
  - ./sunday-memo-home-beta.md
  - ../concepts/robotics-solve-standard.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ../tasks/teleoperation.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../methods/diffusion-policy.md
  - ../concepts/data-flywheel.md
  - ../concepts/embodied-scaling-laws.md
  - ./aloha.md
  - ./1x-technologies.md
  - ./generalist-ai-robotics.md
  - ./tidybot2.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../comparisons/robot-foundation-model-company-paths-2026.md
  - ../../roadmap/depth-loco-manipulation.md
  - ../../roadmap/depth-embodied-data.md
  - ../../roadmap/depth-embodied-eval.md
original:
  - ../../sources/sites/sunday-robotics.md
  - ../../sources/blogs/sunday_series_b_2026-03-12.md
sources:
  - ../../sources/sites/sunday-robotics.md
  - ../../sources/blogs/sunday_act1_zero_robot_data.md
  - ../../sources/blogs/sunday_series_b_2026-03-12.md
  - ../../sources/blogs/sunday_act2_preview.md
  - ../../sources/blogs/sunday_memo_beta_deployment_2026-12-03.md
  - ../../sources/repos/pai_awesome_company_050_sunday-robotics.md
  - ../../sources/sites/robot-foundation-model-company-research-2026.md
summary: "周日机器人（Sunday Robotics，2024 年成立）走「1:1 同构 Skill Capture Glove + Skill Transform 零机器人数据预训练 + Memo 27-DoF 轮式家用整机 + 48 小时数据飞轮」全栈闭源路线；经 ACT-1、1.65 亿美元 B 轮、ACT-2 Solve 评测推进到 2026-12 的 20 户家庭 Beta 部署。"
---

# 周日机器人（Sunday Robotics）

## 一句话定义

**Sunday Robotics（Sunday Inc，2024 年由 Tony Zhao 与 Cheng Chi 在硅谷创立）是一家全栈闭源的家用通用机器人公司，通过与 Memo 三指手 1:1 共设计的穿戴式 Skill Capture Glove 替代传统遥操作采数，将人类家庭示范转化为 ACT-1 / ACT-2 基础模型并部署于 27-DoF 轮式移动机器人 Memo。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ACT | Autonomous Capability Transformer（Sunday 系列名） | 公司自研家用机器人基础模型系列（ACT-1 / ACT-2） |
| MD | Memory Developer | Sunday 招募并寄送 Skill Capture Glove 在全美真实家庭采数的贡献者 |
| Solve | （Sunday 术语）可靠能力声明 | Performance × Scope × Adaptation cost 三元组评测标准 |
| DoF | Degrees of Freedom | 自由度；Memo 整机合计 27 DoF |
| IP66 / IP67 | Ingress Protection 66 / 67 | 整机防尘防水等级；Memo 下臂 IP66、手部 IP67 |
| OTA | Over-the-Air Update | 家庭 Beta 期间向机队推送模型更新（试点周均 2 次） |

## 为什么重要

1. **学术方法到闭源垂直整合的产业样本：** 联合创始人 Tony Zhao（ALOHA / ACT）与 Cheng Chi（Diffusion Policy / UMI）把「低成本人类演示采集」路线推进成 **1:1 机械同构手套（Skill Capture Glove）+ 运动学/视觉对齐（Skill Transform）+ 自研轮式整机（Memo）** 的闭源飞轮，正面对比 [1X](./1x-technologies.md)（遥操作 + 世界模型 + 双足 NEO）和 [Generalist AI](./generalist-ai-robotics.md)（超大规模自有交互数据）。
2. **用轮式被动稳定与三指夹爪做家用工程取舍：** 不追求双足仿人外观或全驱动五指手，Memo 采用 **低重心四轮被动稳定底盘 + 柔顺控制 + 三指 IP67 夹爪**，在断电防跌落、触地与 2.1 m 高空取放之间折中。
3. **推进真实部署与可审计口径：** 从 2026-07 的 [Solve 标准](../concepts/robotics-solve-standard.md) 到 2026-12 的 [Memo 家庭 Beta](./sunday-memo-home-beta.md)（20 户真实家庭试点），公开区分了「按规则计分的叠衣成功率（99.1%）」与「总任务时长非遥操作占比（99.8%）」。

## 核心信息

| 字段 | 内容 |
|------|------|
| **机构** | 周日机器人（Sunday Robotics / Sunday Inc） |
| **成立年份** | **2024 年**（官网 `/company` 载 Tony Zhao 2024 年退出斯坦福博士与 Cheng Chi 共创；首页载 2024-12 单臂 Memo 完成首个摆鞋任务；官方 GitHub 组织 `github.com/sunday-robotics` 建于 2024-04-28） |
| **创始人** | Tony Zhao（CEO，前 Google DeepMind / Tesla Autopilot，UC Berkeley / Stanford）；Cheng Chi（CTO，UMich / Columbia，2 次最佳论文奖） |
| **团队与地点** | 硅谷 / 加州 Mountain View；官网自报 140+ 工程师、设计师与研究员 |
| **融资（自报）** | 2026-03-12 公布 **$165M Series B（$1.15B 估值）**，Coatue 领投，Bain / Fidelity / Tiger / Benchmark / Conviction / Xtal 等参投 |
| **官方博客入口** | <https://www.sunday.ai/blog> |
| **开源状态** | **确认未开源（全栈闭源）** — 模型权重、训练/推理代码、手套数据与 Memo 硬件未公开；`github.com/sunday-robotics` 仅含 5 个 Apache-2.0 基础设施 fork（`HF = 0`） |

## 核心原理

### 1. 官方技术与部署时间线（`sunday.ai/blog` 全量核查）

| 日期 | 分类 | 官方发布 / 外部条目 | 核心进展 | 站内详情 |
|------|------|----------------------|----------|----------|
| 2024-12 | 里程碑 | Memo 单臂起步（首页） | 单臂原型完成首个任务（摆鞋） | 本页 |
| 2025-11 | Research | [ACT-1: Zero Robot Data](https://www.sunday.ai/blog/no-robot-data) | Skill Capture Glove 1:1 共设计 + Skill Transform（90% 转化）+ 清桌洗碗 / 3D 地图零样本 Airbnb / 叠袜 / 浓缩咖啡 | [ACT-1](./sunday-robotics-act1.md) |
| 2025-11 | Stories | [Wired 专访](https://www.wired.com/story/memo-sunday-robotics-home-robot/) · [No Priors 播客](https://www.youtube.com/watch?v=4-VzXoZqAH0) | 外部媒体/播客报道（披露手套单副约 $400，非官方技术报告） | 本页 / [官网归档](../../sources/sites/sunday-robotics.md) |
| 2026-03 | Company | [Sunday's Series B: No More Demos](https://www.sunday.ai/blog/series-b) | $165M B 轮（$1.15B 估值）；工程/研究/数据 3×/4×/5× 扩编；宣布 2026 秋 Beta | 本页 |
| 2026-07 | Research | [ACT-2 Preview: Generalizing Reliability](https://www.sunday.ai/blog/act-2-preview) | 规模化人类预训练缩小 generalization gap（82%→0%）、单示范 SFT、叠衣 Solve 99.1%（785 次） | [ACT-2](./sunday-robotics-act2.md) · [Solve](../concepts/robotics-solve-standard.md) |
| 2026-12 | Product | [Bringing Intelligence Home (Beta)](https://www.sunday.ai/blog/beta) | 20 户家庭、121 次叠衣、1,860 件衣服；任务时长 99.8% 非遥操作（非成功率）；周均 2 次 OTA | [Memo 家庭 Beta](./sunday-memo-home-beta.md) |

### 2. 全栈闭环机制与硬件规格

```mermaid
flowchart LR
  MD["Memory Developers\n佩戴 Skill Capture Glove 居家采数"] --> QA["多轮人工质检与数据策展\n(Review)"]
  QA --> ST["Skill Transform\n消除人–机运动学与视觉差异"]
  ST --> TRAIN["基础模型持续微调\nACT-1 / ACT-2 (Train)"]
  TRAIN --> EVAL["Memo 真机与耐久三层评测\n48 小时迭代闭环 (Evaluate)"]
  EVAL --> OTA["OTA 推送至家庭 Beta 机队\n(20 户 / 偏好输入 / 无每户后训练)"]
  OTA -->|"接管与长尾反馈"| QA
```

- **Memo 整机参数（`/technology` & `/beta-program`）：** 身高 `1.7 m`（作业常态约 4 ft，垂直可达 `2.1 m` / 触地，水平伸展 `0.8 m`），重 `170 lbs`（约 77 kg）；**27 DoF**（双臂 `2×7` + 双手 `2×4` + 躯干 `1` + 底盘 `4`）；最大移动速度 `1 m/s`，操作运行速度约人类自然速度 `50%`（或采集速度 `60–80%`）；电池续航 `4 h` / 充电 `1 h`；手部 **IP67** / 小臂 **IP66**；配备柔顺控制与断电被动稳定性。
- **数据护城河与迭代速度：** 官网称已寄出数千副手套，构建招募 → 设计规范 → 质检 → 微调 → 每日评测的 **48 小时 / 一周内**闭环；2026-12 Beta 试点前报告累计 `4,400+ h` 真机评估及单机 ~50 h 老化/标定验证。

## 工程实践

| 维度 | 工程读法 |
|------|----------|
| **开源与复现核查** | **确认未开源**。`github.com/sunday-robotics` 仅 5 个 0★ 基础设施 fork，Hugging Face 0 模型/数据集；无法下载复现，可复现对照请看 [TidyBot2](./tidybot2.md)、[ALOHA](./aloha.md) 与 [Learning to Fold](./paper-lehome-learning-to-fold.md) |
| **源码运行时序图** | **不适用**（全栈闭源，无公开训练/推理代码仓与运行入口） |
| **评测口径对齐** | 引用 Sunday 指标时须区分 **ACT-2（785 次按锁定 rubric 叠衣成功率 99.1%）** 与 **Beta（20 户总任务时长非遥操作占比 99.8%，平均每次接管 < 3 分钟）**，二者不可直接并列排名 |
| **策略归属与清单合并** | 本页合并原 `awesome-physical-ai` 第 050 条清单占位页（`painode-050-sundayrobotics`），以官方全站核查为准 |

## 源码运行时序图

**不适用**（全栈闭源：官方 `github.com/sunday-robotics` 仅基础设施 fork，Hugging Face 公开模型与数据集均为 0，无公开训练或推理源码入口）。

## 局限与风险

- **无同行评审与第三方审计：** 所有研究、融资、48 小时周期、90% 转化率、99.1% 成功率与 99.8% 自主时间均来自公司官网博客或官方通报，尚无 arXiv 论文、独立基准评测或逐户原始日志。
- **架构与数据规模不透明：** ACT-1 / ACT-2 的网络参数量、骨干结构、动作频率、总训练小时数与人–机混合配比均未公开。
- **硬件依赖与任务边界：** 首轮家庭 Beta 明确聚焦叠衣与分类，依赖伴侣 App / 语音 / 按键触发，且试点临时佩戴 LiDAR 采集深度真值（纯相机方案尚待后续验证）；厨房清桌与咖啡演示尚未在家庭 Beta 中规模验证。
- **成立日期精度边界：** 官网未公布具体工商注册月日，仅在 `/company` 确认 **2024 年**创立（辅以 GitHub 组织创建日 2024-04-28 与 2024-12 首个单臂任务交叉佐证）。

## 关联页面

- [ACT-1：零机器人数据基础模型](./sunday-robotics-act1.md) — Skill Capture Glove 1:1 共设计与 Skill Transform 管线
- [ACT-2：泛化可靠性与叠衣 Solve](./sunday-robotics-act2.md) — 规模化预训练缩小 generalization gap 与 785 次叠衣评测
- [Sunday Memo 家庭 Beta](./sunday-memo-home-beta.md) — 20 户真实家庭试点与任务时长自主占比口径
- [Robotics Solve 标准](../concepts/robotics-solve-standard.md) — Performance × Scope × Adaptation cost 三元组框架
- [Manipulation](../tasks/manipulation.md) · [Loco-Manipulation](../tasks/loco-manipulation.md) · [Teleoperation](../tasks/teleoperation.md) — 家用移动操作、可变形衣物与穿戴采数任务语境
- [VLA](../methods/vla.md) · [Imitation Learning](../methods/imitation-learning.md) · [Diffusion Policy](../methods/diffusion-policy.md) — 动作生成与模仿学习方法背景
- [Data Flywheel](../concepts/data-flywheel.md) · [Embodied Scaling Laws](../concepts/embodied-scaling-laws.md) — 数据飞轮与缩放规律
- [ALOHA](./aloha.md) · [TidyBot2](./tidybot2.md) — 开源双臂与家庭移动操作平台对照
- [1X Technologies](./1x-technologies.md) · [Generalist AI](./generalist-ai-robotics.md) — 同期闭源家用/通用机器人公司对照
- [机器人基础模型与通用人形：公司技术路线对照（2026）](../comparisons/robot-foundation-model-company-paths-2026.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) · [awesome-physical-ai（natnew）](./awesome-physical-ai-natnew.md) · [awesome-physical-ai（aichr）](./awesome-physical-ai-aichr.md) — 原第 050 号清单映射来源
- [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md) · [具身数据纵深路线](../../roadmap/depth-embodied-data.md) · [具身模型测评纵深路线](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [Sunday Robotics 官网、技术规格与开源核查（2026-12-08）](../../sources/sites/sunday-robotics.md)
- [ACT-1 官方博文归档（2025-11-19）](../../sources/blogs/sunday_act1_zero_robot_data.md)
- [Sunday Series B 融资公告归档（2026-03-12）](../../sources/blogs/sunday_series_b_2026-03-12.md)
- [ACT-2 预览官方博文归档（2026-07-17）](../../sources/blogs/sunday_act2_preview.md)
- [Memo 家庭 Beta 技术报告归档（2026-12-03）](../../sources/blogs/sunday_memo_beta_deployment_2026-12-03.md)
- [awesome-physical-ai 第 050 条策展摘录](../../sources/repos/pai_awesome_company_050_sunday-robotics.md)
- [公司技术入口与开放程度索引](../../sources/sites/robot-foundation-model-company-research-2026.md)

## 推荐继续阅读

- [Sunday Robotics 官方博客](https://www.sunday.ai/blog)
- [Sunday Technology 硬件与数据飞轮规格页](https://www.sunday.ai/technology)
- [Sunday Company 团队与使命页](https://www.sunday.ai/company)
- [Wired 报道：This Home Robot Clears Tables and Loads the Dishwasher All by Itself（2025-11-19）](https://www.wired.com/story/memo-sunday-robotics-home-robot/)
