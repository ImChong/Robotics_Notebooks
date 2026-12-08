# Sunday Robotics（sunday.ai）

- **类型：** 公司 / 家庭通用机器人（官网与技术栈总览）
- **收录日期：** 2026-07-17（2026-12-08 全面复核与全站核查）
- **主站：** <https://www.sunday.ai/>
- **技术页：** <https://www.sunday.ai/technology>
- **公司页：** <https://www.sunday.ai/company>
- **博客索引：** <https://www.sunday.ai/blog>（`/journal` 308 重定向至此）
- **Beta 计划：** <https://www.sunday.ai/beta-program>
- **GitHub 组织：** <https://github.com/sunday-robotics>（绑定 `https://sunday.ai`，创建于 `2024-04-28T17:48:18Z`）
- **说明：** 美国家庭机器人公司 **Sunday Robotics（Sunday Inc）**，对外品牌 **「The helpful robotics company」**；2024 年由 **Tony Zhao**（CEO，ALOHA / ACT 作者）与 **Cheng Chi**（CTO，Diffusion Policy / UMI 作者）在硅谷创立，全栈自研 **Skill Capture Glove**、**Skill Transform**、**Memo**（27 DoF 轮式移动家用机器人）及 **ACT-1 / ACT-2** 基础模型。
- **核对范围：** 2026-12-08 通读 `sunday.ai` 首页、`/company`、`/technology`、`/beta-program` 与 `/blog` 全部 6 条条目索引（含 4 篇官方博文原文与 2 条外部媒体/播客入口），并经 GitHub API 与 Hugging Face API 复核全网开源资产与成立时间依据。
- **通读：** 已完成

## 一句话

端到端垂直整合 **Skill Capture Glove + 48 小时 Memory Developer 数据飞轮 + Memo 27-DoF 轮式硬件 + ACT 基础模型** 的闭源家庭通用机器人路线：以人类手套数据跨越「遥操作死锁」，从 ACT-1 零遥操作预训练走到 ACT-2 Solve 框架与 20 户家庭 Beta 部署。

## 为什么值得保留

- **产业侧「人类手套数据 → 家庭自主部署」全栈样本：** 将创始人学术积累（ALOHA / Diffusion Policy / UMI）产品化为与机器人三指手 **1:1 同构的 Skill Capture Glove** 与 **48h 数据迭代飞轮**，与学术开源路线及商业人形路线构成鲜明对照。
- **Solve 评测标准：** ACT-2 提出的 `Performance × Scope × Adaptation cost` 三元组为拆解机器人「demo 成功率」提供了工程审计框架。
- **Beta 实证口径区分：** 2026-12-03 Beta 报告把「总任务时长非遥操作占比 99.8%」与「按规则计分叠衣成功率 99.1%」区分开，是家庭机器人试点工程透明度的重要参照。

## 项目页与开源资产核查（步骤 2.5 · 2026-12-08 复核）

| 核查项 | 结论 |
|--------|------|
| **主站导航 / Footer / 博客** | Technology、Company、Careers、Blog、Beta Program；**全站无 GitHub / Hugging Face / 模型权重 / 数据集下载入口** |
| **GitHub 官方组织** | [`github.com/sunday-robotics`](https://github.com/sunday-robotics)（主页写 `https://sunday.ai`，`created_at: 2024-04-28`）共 **5 个公开仓库**，**全部为 Apache-2.0 基础设施/运维 fork 且均为 0★**（`uvloop`、`redis-operator`、`serverless-registry`、`cloudflare-os-starter`、`cloudflare-os-workshop`）——**无任何机器人模型、控制、硬件或数据集仓库** |
| **Hugging Face 检索** | `author=sunday-robotics` / `sundayrobotics` / `SundayRobotics` 模型与数据集均返回 `[]`（0 资产） |
| **开放程度** | **确认未开源（全栈闭源）** — ACT-1/ACT-2 训练与推理代码、模型权重、Skill Capture Glove 数据集与固件、Memo 完整硬件设计均未公开 |
| **公开资料范围** | 官方博文（4 篇）、评估视频、BibTeX（ACT-2）、硬件/安全规格（`/technology`）、Beta 报名与 FAQ（`/beta-program`） |

- **代码：** 无官方机器人代码仓（`github.com/sunday-robotics` 仅 5 个运维/云原生 fork）
- **数据集：** **未公开**（Memory Developers 采得的人类手套与机队数据为专有资产）
- **模型 checkpoint：** **未公开**

## 公司档案与成立依据（2026-12-08 核实）

| 字段 | 核查结论 | 一手来源 |
|------|----------|----------|
| **成立年份** | **2024 年**（具体工商注册日官网未明写；多条一手时间戳锚定 2024） | `/company` 写 Tony Zhao 于 **2024 年**退出斯坦福 CS 博士与 Cheng Chi 共同创立；`/` 写 **2024-12** 单臂 Memo 学会首个任务（摆鞋）；官方 GitHub 组织 `github.com/sunday-robotics` 创建于 **2024-04-28** |
| **联合创始人** | **Tony Zhao（CEO）**：UC Berkeley EECS B.S. (2021)、Stanford CS PhD (2024 退学，师从 Sergey Levine 与 Chelsea Finn)，ALOHA/ACT 核心作者，曾任 Google DeepMind 与 Tesla Autopilot；**Cheng Chi（CTO）**：UMich CS B.S.、Columbia CS PhD（师从 Shuran Song），Diffusion Policy 与 UMI 发明者，2 次最佳论文奖 + 2 次最佳系统论文入围 | [sunday.ai/company](https://www.sunday.ai/company) |
| **团队规模与地点** | 硅谷（公司页自报 **140+** 工程师、设计师与研究员；Wired 报道位于加州 Mountain View） | `/company` · Wired (2025-11-19) |
| **融资** | 2026-03-12 公布 **$165M Series B（$1.15B 估值）**，Coatue 领投（Thomas Laffont 入董事会），Bain Capital Ventures、Fidelity、Tiger Global、Benchmark、Conviction、Xtal Ventures 等参投 | [sunday.ai/blog/series-b](https://www.sunday.ai/blog/series-b) |

## 官方博客全量索引（`sunday.ai/blog` · 2026-12-08 共 6 条）

| 日期 | 分类 | 标题与链接 | 性质与核心内容 | 本库归档 |
|------|------|------------|----------------|----------|
| 2025-11-19 | Research | [ACT-1: A Robot Foundation Model Trained on Zero Robot Data](https://www.sunday.ai/blog/no-robot-data) | **官方技术博文**：Skill Capture Glove 1:1 共设计 + Skill Transform（90% 转化率）+ Table-to-Dishwasher（33/68 交互，>130 ft）+ 3D 地图未见 Airbnb 零样本 + 叠袜/意式浓缩 | [sunday_act1_zero_robot_data.md](../blogs/sunday_act1_zero_robot_data.md) |
| 2025-11-19 | Stories | [This Home Robot Clears Tables and Loads the Dishwasher All by Itself](https://www.wired.com/story/memo-sunday-robotics-home-robot/) | **外部媒体报道（Wired）**：首秀实地评测，披露手套单副约 $400 及 Memo 外观与定位 | —（非官方一手技术报告） |
| 2025-11-19 | Stories | [No Priors Episode \| Conviction](https://www.youtube.com/watch?v=4-VzXoZqAH0) | **外部播客（YouTube）**：Conviction No Priors 访谈 | —（外部音视频条目） |
| 2026-03-12 | Company | [Sunday's Series B: No More Demos](https://www.sunday.ai/blog/series-b) | **官方公司博文**：$165M B 轮（$1.15B 估值）、工程/研究/数据 3×/4×/5× 扩编、2026 秋 Beta 宣言 | [sunday_series_b_2026-03-12.md](../blogs/sunday_series_b_2026-03-12.md) |
| 2026-07-17 | Research | [ACT-2 Preview: Generalizing Reliability](https://www.sunday.ai/blog/act-2-preview) | **官方技术博文**：规模化预训练缩小 generalization gap（82%→0%）、单示范 SFT、Solve 三元组、785 次叠衣 99.1% | [sunday_act2_preview.md](../blogs/sunday_act2_preview.md) |
| 2026-12-03 | Product | [Bringing Intelligence Home: The Full Stack Behind Memo's First Autonomous Deployments](https://www.sunday.ai/blog/beta) | **官方部署报告**：20 户、121 次叠衣、1,860 件衣服；任务时长 99.8% 非遥操作（非成功率）；周均 2 次 OTA、4,400+ h 真机评测 | [sunday_memo_beta_deployment_2026-12-03.md](../blogs/sunday_memo_beta_deployment_2026-12-03.md) |

## Memo 硬件与工程闭环规格（`/technology` & `/beta-program`）

- **整机维度：** 身高 **1.7 m**（常规作业约 4 ft / 1.22 m，可低至触地、臂伸高达 7 ft / 垂直 **2.1 m**、水平 **0.8 m**）；整机重 **170 lbs（约 77 kg）**；软质可擦拭硅胶 + 刚弹复合外壳。
- **自由度（总计 27 DoF）：** 双臂 **2 × 7**、双手 **2 × 4**（三指夹持器构型）、躯干 **1**、下肢/移动底盘 **4**。
- **防护与续航：** 手部 **IP67**、小臂 **IP66**；续航 **4 小时** / 充电 **1 小时**（Beta 计划引入自动回充）。
- **运动速度与安全：** 最大导航速度 **1 m/s**；Memory Developers 约以人类自然速度 **50%** 演示，部署模型运行于采集速度的 **60–80%**（FAQ 说明为防碰撞硬限速约人类 50% 节奏）；轮式底盘具 **被动稳定性（passive stability）**（任意位姿断电不倾倒）+ **柔顺控制（compliant control）**（遇人推挤主动退让）+ 动静态避障。
- **48 小时数据迭代飞轮：** 招募全美家庭 **Memory Developers（MDs）** → 下发任务规范（Design）→ 人工多轮打分质检（Review）→ 持续微调配方（Train）→ Memo 每日实测评估（Evaluate），官方宣称采集到能力部署 **最短 48 小时 / 一周内完成**；截至 2026 年已寄出 **数千副** 手套，2024-12 单臂鞋类整理起步，2025-10 扩展至叠袜/玻璃器皿/制浓缩咖啡，2026 秋进入 Founding Families Beta。

## 交叉链接

- Wiki 公司总览：[`wiki/entities/sunday-robotics.md`](../../wiki/entities/sunday-robotics.md)
- Wiki 模型与部署节点：[`sunday-robotics-act1.md`](../../wiki/entities/sunday-robotics-act1.md) · [`sunday-robotics-act2.md`](../../wiki/entities/sunday-robotics-act2.md) · [`sunday-memo-home-beta.md`](../../wiki/entities/sunday-memo-home-beta.md)
- Wiki 概念与公司对比：[`robotics-solve-standard.md`](../../wiki/concepts/robotics-solve-standard.md) · [`robot-foundation-model-company-paths-2026.md`](../../wiki/comparisons/robot-foundation-model-company-paths-2026.md)
- 外部硬件科普引用：[`humanoid-hardware-101-sensing-end-effectors.md`](../../wiki/overview/humanoid-hardware-101-sensing-end-effectors.md)
