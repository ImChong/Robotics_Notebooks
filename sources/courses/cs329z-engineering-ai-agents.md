# CS 329Z: Engineering AI Agents · 斯坦福大学 AI 智能体工程

- **类型：** 课程（含课程主页、Stanford Online 视频合集与开源作业归档）
- **机构：** 斯坦福大学（Stanford University）
- **学期：** 2026 年秋季（2026–2027 Autumn 1，3 学分，课程号 27855）
- **教师：** Diyi Yang、Michael Ryan、John Yang
- **助教（TA）：** Owen Queen、Anusheh Chaudry、Shreyas Sharma、Houjun Liu
- **课程主页与课表：** https://cs329z.stanford.edu/（站点源码：`https://github.com/cs329z/cs329z.github.io`）
- **课程说明：** https://cs329z.stanford.edu/logistics.html
- **项目要求：** https://cs329z.stanford.edu/project.html
- **学生论文短讲索引：** https://cs329z.stanford.edu/paper-videos.html（共 14 支，2026-12-20 上线）
- **HW2 提交画廊：** https://cs329z.stanford.edu/hw2-submissions/（104 道匿名学生评测题）
- **Stanford Online 播放列表：** https://www.youtube.com/playlist?list=PLPRcF5HR02_U（**18** 支公开视频，总时长 23:02:41，最后更新 2026-12-04，截至 2026-12-23 累计 175,835 次播放）
- **公开第一讲：** https://www.youtube.com/watch?v=DGI4vucR71w
- **课程代码：** https://github.com/cs329z · [全量 5 仓固定版本、许可证与 104 题核验](../repos/cs329z-course-code.md)
- **本次复核日期：** 2026-12-23
- **核对范围：** 2026-12-23 读取课程站点源码仓库 `cs329z.github.io` 的 `data/staff.json`、`data/schedule.json`、`data/deadlines.json`、`data/paper_videos.json`、`pages/coursework.md`、`pages/welcome.md` 及官网公开 HTML 页面；通过 `yt-dlp` 拉取 YouTube 播放列表 `PLPRcF5HR02_U` 全部 18 条视频元数据，并单独核实课表上的第 16 场客座课视频 `heiGKFgvJvk`（公开但未加入该播放列表）。2026-12-22 与 2026-11-27 曾通读公开课程主页、课表、课程说明、项目要求与前四仓讲义/入口。本条为课程级与元数据核对归档，未逐讲观看视频或通读全部扩展论文与学生作业正文。
- **通读：** 已完成

## 完整课表与 Stanford Online 视频核对（2026 秋季）

课程站点 `data/schedule.json` 共列 **19 场授课/客座/对谈**（另有第 10 周 2 次感恩节停课与 12 月 9 日 Final Project Demo Day）。其中 **17/19** 场有公开 PDF 课件（仅 Andrew Ng 对谈与 SWE-bench 客座课无课件），**19/19** 场均有 Stanford Online 公开 YouTube 视频（总时长 87,901 秒 = **24:25:01**）。

> **编号与缺口核实**：YouTube 播放列表 `PLPRcF5HR02_U` 收录了其中 **18** 支视频（82,961 秒 = **23:02:41**）；第 16 场 **SWE-bench 客座课**（`heiGKFgvJvk`，82:20，2026-11-30 发布，公开状态 `public`，截至 2026-12-23 播放 12,739 次）已挂在课程官网，但**未加入该播放列表**。此外，YouTube 标题的「Lecture N」跳过客座课与对谈，因此官网第 19 场 Proactive Agents 在 YouTube 标题中标为「Lecture 16」。

| 官网序号 | 周次 | 日期 | 主题（主讲/嘉宾） | 课件 | 视频（时长） | 播放列表 |
|---|---|---|---|---|---|---|
| 1 | W1 | Wed Sep 23 | Introduction — What Are Agentic Systems? | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf) | [`DGI4vucR71w`](https://youtu.be/DGI4vucR71w)（69:36） | 在（YT Lec 1） |
| 2 | W2 | Mon Sep 28 | LLMs for Builders | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf) | [`Vr1NzH8bT44`](https://youtu.be/Vr1NzH8bT44)（77:53） | 在（YT Lec 2） |
| 3 | W2 | Wed Sep 30 | Retrieval-Augmented Generation (RAG) | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf) | [`psLc-46GqY0`](https://youtu.be/psLc-46GqY0)（76:31） | 在（YT Lec 3） |
| 4 | W3 | Mon Oct 5 | Tool Use & Function Calling | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf) | [`s0S38lz6O7M`](https://youtu.be/s0S38lz6O7M)（79:16） | 在（YT Lec 4） |
| 5 | W3 | Wed Oct 7 | Frameworks & Orchestration（含 [lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks)） | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf) | [`q0Q-Hy8TTps`](https://youtu.be/q0Q-Hy8TTps)（77:14） | 在（YT Lec 5） |
| 6 | W4 | Mon Oct 12 | Agent Design Patterns & Scaffolds | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture06.pdf) | [`JC_pLC5EX_w`](https://youtu.be/JC_pLC5EX_w)（76:51） | 在（YT Lec 6） |
| 7 | W4 | Wed Oct 14 | Agent Memory Architectures | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture07.pdf) | [`qh5tP6PBZ6U`](https://youtu.be/qh5tP6PBZ6U)（78:55） | 在（YT Lec 7） |
| 8 | W5 | Mon Oct 19 | Multi-Agent Systems | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture08.pdf) | [`TlX_ft_PQIM`](https://youtu.be/TlX_ft_PQIM)（78:56） | 在（YT Lec 8） |
| 9 | W5 | Wed Oct 21 | Optimization（Prompts vs. Weights: GEPA, GRPO） | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf) | [`e_m99aR7_3Q`](https://youtu.be/e_m99aR7_3Q)（80:34） | 在（YT Lec 9） |
| 10 | W6 | Mon Oct 26 | Guest Lecture: Terminal-Bench（Ryan Marten, Alex Shaw） | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture10.pdf) | [`7GW-9ug2nvw`](https://youtu.be/7GW-9ug2nvw)（73:24） | 在（Guest） |
| 11 | W6 | Wed Oct 28 | What Data Do Agents Need? | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture11.pdf) | [`HbgZFwWj4vY`](https://youtu.be/HbgZFwWj4vY)（84:38） | 在（YT Lec 10） |
| 12 | W7 | Mon Nov 2 | Data Selection & Quality | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture12.pdf) | [`y2cwbmOy12U`](https://youtu.be/y2cwbmOy12U)（74:58） | 在（YT Lec 11） |
| 13 | W7 | Wed Nov 4 | Evaluation Fundamentals & Benchmark Design | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf) | [`_iVIugwpiUI`](https://youtu.be/_iVIugwpiUI)（81:11） | 在（YT Lec 12） |
| 14 | W8 | Mon Nov 9 | Fireside Chat with Andrew Ng（Diyi Yang 主持） | — | [`aDHf1r6ZZRA`](https://youtu.be/aDHf1r6ZZRA)（70:51） | 在（Chat） |
| 15 | W8 | Wed Nov 11 | LLM-as-Judge & Evaluation Infrastructure | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture15.pdf) | [`J61-q-mk9y0`](https://youtu.be/J61-q-mk9y0)（80:02） | 在（YT Lec 13） |
| 16 | W9 | Mon Nov 16 | Guest Lecture: SWE-bench（Carlos Jimenez, Alexander Wettig） | — | [`heiGKFgvJvk`](https://youtu.be/heiGKFgvJvk)（82:20） | **不在播放列表**（公开） |
| 17 | W9 | Wed Nov 18 | Agent Safety & Guardrails | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture17.pdf) | [`svGRZtwuUs4`](https://youtu.be/svGRZtwuUs4)（77:10） | 在（YT Lec 14） |
| 18 | W11 | Mon Nov 30 | Coding & Software Agents | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf) | [`kx6314HoVPI`](https://youtu.be/kx6314HoVPI)（82:31） | 在（YT Lec 15） |
| 19 | W11 | Wed Dec 2 | Proactive Agents | [PDF](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf) | [`qGPH0rxoBwE`](https://youtu.be/qGPH0rxoBwE)（62:10） | 在（YT Lec 16） |
| — | Finals | Wed Dec 9 | Final Project Demo Day（3:30–6:30 p.m.） | — | — | — |

## 作业、评分与关键日期

评分权重（来自 `pages/coursework.md`）：期末项目 **40%**（提案 5% / 期中报告 5% / 期中演示 5% / 最终提交 15% / 最终演示 10%）、作业 **15%**（HW1 7.5% / HW2 7.5%）、作业随堂测验 **15%**、论文短讲视频 **10%**、同行评审 **20%**（论文视频 / 期中演示 / HW2 评测 / 最终演示各 5%）。

- **先修要求：** CS224N、CS224U、CS224V、CS336 或同等 NLP 背景。
- **关键节点（2026 秋季）：** HW1 发布 Oct 5 / 截止 Oct 30；HW2 发布 Nov 1（官网 `deadlines.json` 仍写旧地址 `assignment2-harness`，实测 301 重定向至 `assignment2-evals`）/ 截止 Nov 23；Paper Video 截止 Nov 13；HW2 同行评审截止 Dec 5；Demo Day Dec 9；最终报告截止 Dec 11。
- **公开材料边界：** 注册课程的 Canvas、Ed Discussion、提交与评分不在公开范围内；学生短讲（14 支）与 HW2 提交集（104 题）均仅包含经学生同意/匿名公开的选集，不能替代作者论文原文或官方基准。

## 一手资料导航

| 内容 | 官方材料 |
|---|---|
| 课程起点：复合系统、固定流程和动态决策的界线 | [第一讲视频](https://www.youtube.com/watch?v=DGI4vucR71w) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf) |
| 用相同的日历任务学习编排与框架 | [Frameworks & Orchestration 教学仓库](https://github.com/cs329z/lecture5-frameworks) · [课件](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf) |
| 从检索与单次调用到带工具的运行框架 | [HW1 讲义](https://github.com/cs329z/assignment1-harness/blob/95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3/cs329z_assignment1_harness.pdf) |
| 定义评测任务、终止条件，分析轨迹与评估器输出 | [11 月 4 日评测课件](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf) · [HW2 讲义](https://github.com/cs329z/assignment2-evals/blob/3a649d8da0dc6cb0422e6ce7ce7068c3b98be1db/cs329z_assignment2_evaluation.pdf) · [HW2 104 题匿名提交集](https://github.com/cs329z/hw2-submissions) |
| 工具权限、隐私风险、隔离和人工审批 | [11 月 18 日安全课件](https://web.stanford.edu/class/cs329z/slides/lecture17.pdf) |

- **沉淀到 wiki：** [Stanford CS 329Z 课程导航](../../wiki/entities/stanford-cs329z-engineering-ai-agents.md)
