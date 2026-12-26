# CMU 11-768: AI Agents · 卡内基梅隆大学 AI 智能体

- **类型：** 课程与课件
- **机构：** 卡内基梅隆大学（Carnegie Mellon University）
- **学期：** 2026 年秋季
- **教师：** Daniel Fried、Graham Neubig
- **课程主页：** https://www.cmu-agents.com/
- **课程视频入口：** https://www.youtube.com/playlist?list=PLSN0qpDfUvTM （课程站点 14 个明确带该 playlist 参数的视频链接；另外站点脚本出现 2 个独立视频链接，未确认整份播放列表的实际条目或逐个播放）
- **课程代码：** https://github.com/cmu-agents （三份作业各自归档）
- **核对范围：** 2026-12-26 读取官方课程主页的实际课程数据与课件、75 条 readings + 423 条 references（共 498 条记录，按地址去重 453 个）；逐页通读 21 个公开 PDF 提取到的文本（共 1220 页），包括可提取公式、表格、图注、正文与附录。图像内未提取的内容未逐图核读，没有观看全套视频或逐篇读取 453 条扩展文献；课程级收录已完成。三份作业的说明、核心实现与确切版本分别见下。
- **通读：** 已完成

## 课件目录（按站点所列公开材料顺序）

| 顺序 | 主题 | 官方课件 | 页数 | 核读重点 |
|---|---|---|---:|---|
| 1 | 智能体基础 | [PDF](https://www.cmu-agents.com/slides/lecture-01-agents.pdf) | 39 | 模型与 Harness 边界、感知—行动—反馈、工具及预算。 |
| 2 | 工具接口 | [PDF](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf) | 60 | 结构化参数不保证语义或授权；区分调用顺序、并发与副作用。 |
| 3 | 长上下文 | [PDF](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf) | 54 | 上下文长度和 KV 缓存、精确前缀；压缩保留任务约束与最新工具回合。 |
| 4 | 记忆与技能 | [PDF](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf) | 46 | 事实、事件与技能；检索、准入、失败修复、逐级加载。 |
| 5 | 规划 | [PDF](https://www.cmu-agents.com/slides/lecture-05-planning.pdf) | 48 | 任务分解和前置条件；SayCan 将语义选择与可执行性区分。 |
| 6 | 代码智能体 | [PDF](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf) | 82 | 从代码补全到闭环修改测试；测试通过并不保证全面正确。 |
| 7 | 计算机使用 | [PDF](https://www.cmu-agents.com/slides/lecture-07-computer-use-agents.pdf) | 94 | 像素/结构化观测与工具动作；静态下一步准确率不同于最终终态。 |
| 8 | 监督微调 | [PDF](https://www.cmu-agents.com/slides/lecture-08-sft.pdf) | 49 | 仅监督模型采样目标、保留终止 token 与控制模板；成功轨迹仍可能低质量。 |
| 9 | 强化学习基础 | [PDF](https://www.cmu-agents.com/slides/lecture-09-rl-basics.pdf) | 46 | 策略梯度、基线、GRPO/DrGRPO；同组全等回报没有组内学习信号。 |
| 10 | 深度研究 | [PDF](https://www.cmu-agents.com/slides/lecture-10-deep-research-agents.pdf) | 124 | 多步检索、长文 rubric、声明到引用的支持检查；动态 rubric 与逐步检索。 |
| 11 | 进阶 RL | [PDF](https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf) | 58 | 价值函数/GAE、重要性比、PPO/CISPO/DAPO、独立评测和在策略蒸馏。 |
| 12 | RL 系统 | [PDF](https://www.cmu-agents.com/slides/lecture-12-rl-systems.pdf) | 43 | 推理/训练分工、KV/前缀共享、批处理、TITO、异步陈旧度与通信。 |
| 13 | 安全 | [PDF](https://www.cmu-agents.com/slides/lecture-13-agent-safety.pdf) | 43 | 恶意请求、提示注入、误操作、刷分；隔离及授权、监控、独立评测。 |
| 14 | OpenHands | [PDF](https://www.cmu-agents.com/slides/lecture-14-openhands.pdf) | 44 | Agent/Conversation/Workspace、状态持久化、权限确认、自动化。 |
| 15 | 编排与监控 | [PDF](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf) | 39 | 显式状态图、条件路由、checkpoint/恢复、过程追踪与失败聚类。 |
| 16 | AI 与人类工作 | [PDF](https://www.cmu-agents.com/slides/2026-10-27-zora-wang.pdf) | 62 | 任务、环境、评测构念效度；人机协作、隐私和实际工作适配。 |
| 17 | 多智能体 | [PDF](https://www.cmu-agents.com/slides/lecture-18-multi-agent-systems.pdf) | 44 | 并发与角色分工、DAG、共享状态；独立采样与通信团队消融。 |
| 18 | 协作式交互 | [PDF](https://www.cmu-agents.com/slides/2026-11-10-valerie-chen.pdf) | 89 | 混合主动性、人类反馈稀疏时的评估、生产力与理解的区别。 |
| 19 | 轨迹搜索 | [PDF](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf) | 31 | pass@k 是覆盖率；不完美选择器、轨迹修订、Harness 搜索。 |
| 20 | 搜索与规划 | [PDF](https://www.cmu-agents.com/slides/2026-11-17-jy-koh.pdf) | 100 | 部分解搜索、世界模型预测与实际核验、递归分工、关键路径。 |
| 21 | 可信智能体 | [PDF](https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf) | 25 | 可靠性与校准信任、pass^k、过程约束、可审计证据与有界自主权。 |

注意课件文件序列不是严格的课程讲次编号（第 17 份题名 Lecture 18；第 19 份题名 Lecture 20；客座课用日期命名）。1220 页是文件页数，不表示 1220 张独立幻灯片内容（有动画重复页）。

## 官方视频与扩展资料边界

官网发布的 14 个带播放列表参数的 ID：

- [1](https://www.youtube.com/watch?v=UwfjzyLnvMg&list=PLSN0qpDfUvTM&index=1)
- [2](https://www.youtube.com/watch?v=jXChFB4JSyw&list=PLSN0qpDfUvTM&index=2)
- [3](https://www.youtube.com/watch?v=AiwCCvFW1uE&list=PLSN0qpDfUvTM&index=3)
- [4](https://www.youtube.com/watch?v=6zigF2a-2Pw&list=PLSN0qpDfUvTM&index=4)
- [5](https://www.youtube.com/watch?v=S8v-dR4s29M&list=PLSN0qpDfUvTM&index=5)
- [6](https://www.youtube.com/watch?v=1BWeH1oOM7k&list=PLSN0qpDfUvTM&index=6)
- [7](https://www.youtube.com/watch?v=jwGluLrrqjQ&list=PLSN0qpDfUvTM&index=7)
- [8](https://www.youtube.com/watch?v=O3HSU0AoILc&list=PLSN0qpDfUvTM&index=8)
- [9](https://www.youtube.com/watch?v=paAcPaaYZGM&list=PLSN0qpDfUvTM&index=9)
- [10](https://www.youtube.com/watch?v=nKUBrXFQBUM&list=PLSN0qpDfUvTM&index=10)
- [11](https://www.youtube.com/watch?v=jKx7_fOZRzg&list=PLSN0qpDfUvTM&index=11)
- [12](https://www.youtube.com/watch?v=dwR6NP9nI-8&list=PLSN0qpDfUvTM&index=12)
- [13](https://www.youtube.com/watch?v=Mbonnq-PUGM&list=PLSN0qpDfUvTM&index=13)
- [14](https://www.youtube.com/watch?v=VAzZkT68h2Q&list=PLSN0qpDfUvTM&index=14)

另外脚本包含 [fjHtjT7GO1c](https://www.youtube.com/watch?v=fjHtjT7GO1c) 与 [87DyyMV0kCY](https://www.youtube.com/watch?v=87DyyMV0kCY) 两个无 playlist 参数的视频地址，不能据此断定它们属于同一合集；用户转发的「21讲」不是已核验的实际视频数。

## 关键实验口径（课件引用，不冒充独立复现实验）

- Lecture 9：二选一 bandit 示例，真实梯度 0.1875；示例 baseline 0.5 降低估计 SD（0.325 → 0.108），不是任何 RL 任务的固定收益；组均值包含本组样本，不能照搬独立 baseline 的证明。
- Lecture 10：ScholarQA 的 12 个问题、2 个系统、每回答两位专家的评分专家—模型一致率 79%，专家—专家 80%；范围有限。ResearchQA 的 rubric 审计发现约 15% 有空洞、错误或模糊条件。
- Lecture 11–12：只修正当前 token 的 likelihood ratio 不保证整条轨迹的状态分布匹配；1.05 的每步比率连续相乘 100 次约为 132。日志中的训练、评测、实际执行与权重快照不要混为一谈。
- Lecture 17：Terminal-Bench 2.0 的独立 pass@2 均值 62.36%，通信 team@2 60.67%；通信有协调代价。Lecture 20：MACU 的不同基准准确率和时间可以同时改善，也可能以更慢换更高成功率。
- Lecture 19：固定 p 且独立采样时，pass@k = 1 − (1 − p)^k。不是最终 selector 成功率；例子 p=.25、真接受率 .95、假接受率 .10 时选择首个通过的长期上限 .76。

## 相关代码入口

- [作业 1](../repos/cmu-11768-assignment-1.md)，官方仓库 https://github.com/cmu-agents/assignment-1。
- [作业 2](../repos/cmu-11768-assignment-2.md)，官方仓库 https://github.com/cmu-agents/assignment-2。
- [作业 3](../repos/cmu-11768-assignment-3.md)，官方仓库 https://github.com/cmu-agents/assignment-3。

## Wiki 映射

- [课程实体](../../wiki/entities/cmu-11768-ai-agents.md)
