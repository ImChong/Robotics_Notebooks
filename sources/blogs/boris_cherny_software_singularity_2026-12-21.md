# We are entering the software singularity / 我们正在进入软件奇点

> 一手来源归档：Boris Cherny 个人博客文章与对应 X 原帖的结构化研读记录；非逐字转载，未采信二手媒体转述。

- **类型：** blog（个人工程随笔 / 论述文 + 对应 X 原帖）
- **作者：** Boris Cherny（`@bcherny`，Anthropic 工程师、Claude Code 创建者、《Programming TypeScript》作者）
- **机构：** Anthropic（个人博客观点，引用了 Anthropic 公开资料与作者内部观察）
- **发布日期：** 2026-12-21（博客 JSON-LD / Atom feed `2026-12-21T00:00:00+00:00`；X 原帖 `2026-12-21T23:47:30+00:00`，合北京时间 `2026-12-22 07:47:30`）
- **入库日期：** 2026-12-24
- **博客原文：** https://borischerny.com/ai/2026/12/21/software-singularity.html
- **X 原帖：** https://x.com/bcherny/status/2135160262756123032（已通过官方 `publish.twitter.com/oembed` 与 `api.fxtwitter.com` 双重核实）
- **版本：** 网页公开版（Atom feed `<updated>2026-12-22T04:25:19+00:00</updated>`，2026-12-24 抓取核对）
- **核对范围：** 通读博客全文、5 张配图（`dots.png`、`planets.png`、`leverage.png`、`inside.png`、`closing-4-prompt.png`）、31 条正文超链接清单及 X 原帖全文；抽样核验了文内引用的关键公开链接标题与可达性（METR Q4 2026 更新、arXiv:2503.14499v1、Anthropic Institute RSI、Claude Code 代码评审博文、4-23 事故复盘、Messages API Rust 迁移、Rattle、swb、Omarchy、SEC S-1/A-1）；未展开逐条精读全部 31 个外链，也未读取 `claude.ai/code/cshk_...` 外部交互分享页与 YouTube 视频全文。
- **通读：** 已完成
- **源码可用性：** **不适用**（观点与工程随笔，无文章配套可运行代码仓库）。文内作为例证外链的 `anthropics/rattle`、`senko/swb`、`omarchy.org` 属于各自独立项目，并非本文实现。
- **一句话说明：** 作者以「意愿到机器执行的摩擦」重述 1948 年以来软件编程的三阶段演进，将**软件奇点（software singularity）**定义为「构建软件快于规划软件的拐点」，并结合 Claude Code 团队实践指出：瓶颈正从编写代码转向明确产品问题、高层系统设计、假设验证以及跨团队协调。
- **沉淀到 wiki：** [软件奇点（Software Singularity）](../../wiki/concepts/software-singularity.md)

## X 原帖核实记录

用户最初提供的线索为带量子位水印的 X 截图（显示时间 `2026年12月22日 7:47`）。经公开接口核对，对应原帖为：

- **URL：** `https://x.com/bcherny/status/2135160262756123032`
- **发布时间：** `Mon Dec 21 23:47:30 +0000 2026`（UTC+8 为 `2026-12-22 07:47:30`，与截图分钟级一致）
- **原帖文本要点：** 作者称过去数月一直在思考当前所处的软件时代——编程方式、团队构建方式、规划时间尺度与目标野心都在变化，“we all get to decide what's next”，并直接附上上述博客 URL（短链展开为 `https://borischerny.com/ai/2026/12/21/software-singularity.html`）。
- **核实快照指标（2026-12-24 读取 `api.fxtwitter.com`，仅作时效记录）：** 浏览 1,717,998、点赞 10,826、转发 1,095、引用 480、回复 503、书签 14,729。
- **去重排除：** 同日另一条 `@bcherny` 推文（`status/2135104183485501802`，发布于 `2026-12-21T20:04:40+00:00`）是 Claude Code 假期 2× 用量公告，与本文无关。

## 核心定义与三阶段演进

作者用 **friction（摩擦）** / 经济学里的 **transaction cost（交易成本）** 描述「人想要的意图」与「机器实际执行」之间的开销，据此将软件编程划分为三个时代：

| 时代 | 年份 | 代表抽象 | 配图量化/视觉表述（原图注记） |
|------|------|----------|-------------------------------|
| 机器码与汇编 | 1948–1957 | 虚拟指令载入内存，取代打孔卡与物理开关 | `dots.png`：每程序约数千字符（Machine code / Assembly 中位簇处于 2,000–4,000 量级，对数轴）；`planets.png`：1955 年约 **1,200 人**能写软件 |
| 高级语言 | 1957–2024 | COBOL、Prolog、C、Python、Haskell、Java、Go、Rust 等，把部分工作交给编译器 | `dots.png`：中位簇降至约 400–1,200 字符（下降约一个数量级）；`planets.png`：2025 年约 **4,700 万人**能写软件 |
| 提示词驱动 AI（Prompting AI） | 2024–至今 | 用自然语言（英文、日文、西班牙文等）提示模型生成源码，演进为 Agent 及 Agent 管理 Agent | `dots.png`：Prompting 橙色簇中位降至约 130–140 字符（再降约一个数量级）；`planets.png`：潜在可达 **83 亿人**（“potentially”） |

其余配图：
- `leverage.png`：以四棵分叉树并列展示杠杆跃迁——Speech（史前）、Printing press（约 1450）、Software（1948）、AI（2024）。
- `inside.png`：人物站在事件视界/漩涡前（奇点视觉隐喻）。
- `closing-4-prompt.png`：命令提示符 `>` 与橙色光标块。

**软件奇点定义（原文核心句）：**

> “the point at which software becomes faster to build than to plan.”

作者特意区分了这一窄义概念与 I. J. Good、Vernor Vinge、Ray Kurzweil、Robin Hanson 论述的**一般技术奇点（general singularity）**：软件奇点不要求机器全面比人类更聪明，只要求机器把想法转成可运行软件的速度快于人类决定下一步要做什么的速度；作者同时谨慎表述，“perhaps” 它可能是正在形成中的一般奇点的早期证据。

## 文内引用的关键数据与口径核对

以下均为原文陈述或外链引用的数字，保留来源口径差异，不视为独立第三方统一基准：

| 指标 | 原文表述 | 文内指向来源 | 口径与边界提示 |
|------|----------|--------------|----------------|
| 模型自主完成任务时长（熟练人类工时） | 2025-03 约 **50 分钟** → 当下（文发于 2026-12）约 **30–40 小时**，实践中常更长 | [arXiv:2503.14499v1](https://arxiv.org/html/2503.14499v1)（METR 长任务研究）；[METR Q4 2026 更新](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) | 基准任务定义与测量方法跨期变化；不代表所有真实工程场景都能零干预运行 30–40 小时 |
| Anthropic 内部 Claude 合并代码占比 | 2025-02 Claude Code 发布时为**低个位数** → 15 个月后 **>80%** → 当下**接近 100%**；作者本人**超过一年未手写一行代码** | [YouTube 链接](https://www.youtube.com/watch?v=Ghu6Od2nCuA) 与作者自述 | 属单一前沿 AI 实验室内部自报；「生成/合并占比」≠「零人工审查或架构决策」 |
| Google 新代码 AI 生成占比 | 约一年半内**增至 3 倍，达 75%（three-quarters）** | Semafor（2026-04-24 报道） | 文中另引 Spotify、Shopify、Airbnb、GM、Coinbase 报道作为行业趋势例证，未做同口径横评 |
| Anthropic 产品工程师人均产出 | 相当于几年前 **10–100 名工程师**，且增速仍在加快 | [SEC EDGAR Anthropic S-1/A-1](https://www.sec.gov/Archives/edgar/data/2130357/000162828026068676/anthropicpbc-sx1ax1.htm#:~:text=the%20preceding%20quarter.-,Operating,-Efficiency) | **原文显式限定**：该表述针对**产品开发速度**，**不是**关于[模型研究（RSI）](https://www.anthropic.com/institute/recursive-self-improvement)加速的声明 |
| 发布缺陷与可靠性 | 代码产出增加的同时，上线缺陷**显著下降** | [Solving code review at Anthropic](https://claude.dev/blog/solving-code-review-at-anthropic/)（[本站归档](anthropic_claude_code_review_2026-10-15.md)） | 与多层自动检查、评审和回滚机制耦合，不能单归因于模型本身 |
| 4 月质量事故教训 | 作者 3 月合入的缺陷让 Claude “健忘”两周，绕过当时所有人工与自动检查；回放审查时 Opus 4.6 仍漏检，10 周后的 Opus 4.7 才捕获 | [April 23 postmortem](https://www.anthropic.com/research/april-23-postmortem)（原链 `/engineering/` 308 跳转至 `/research/`） | 说明 AI 编写与 AI 审查均存在漏检风险，需要把每次失败沉淀为自动化测试/回归防线 |
| 大型工程周期坍缩 | 过去需数百名工程师数年的项目，现在少数工程师**数月**可完成 | [Migrating our Messages API to Rust](https://www.anthropic.com/research/migrating-api-to-rust) | 文中同时承认跨团队、非工程职能协调及公司流程仍是显著例外 |

## 工程实践与组织变化（原文核心观察）

1. **双重杠杆（double-leveraged）：** 瓶颈逐环排查覆盖设计、编码、权限提示、代码评审、合入审批与安全评审。因为基础设施本身也用代码表达，模型既写业务代码，又改进交付基础设施本身。
2. **组织授权与个人范围扩张：** 减少繁文缛节，让 1–2 名工程师端到端拥有过去需要数十乃至数百人的产品域；文内以极小团队构建新编程语言（[anthropics/rattle](https://github.com/anthropics/rattle)）、浏览器（[senko/swb](https://github.com/senko/swb)）和操作系统（[omarchy.org](https://omarchy.org/)）作为例子。
3. **长期路线图坍缩：** Claude Code 团队起步时做 6 个月路线图：第一份实际 4–6 个月完成 → 下一份 2–3 个月 → 再下一份 1 个月 → 此后**放弃长期路线图**，改为设定共同目标与方法、改进迭代与发现下一步的流程，由个人与子团队自主决定实现路径。
4. **核心工作迁移：** 大部分工作不再是写代码，而是**清晰表达（articulating）要构建什么**——产品问题、高层系统设计、以及验证假设的流程；一旦表述清楚，执行交给 Claude，人去构思下一件大事。
5. **失败转自动化：** 作者把每一次失误视为测试案例：复盘、迭代并自动化防线，避免同类问题重演。

## 原文承认的例外与局限

- **组织与非工程瓶颈：** 大型基础设施项目、影响大量用户或跨多团队/跨职能协作的产品变更仍需数月；多数拖慢来自非工程部门协调或公司自身流程。
- **引导模型仍耗费人力：** 在部分场景下，引导模型生成正确代码、一致系统与可用产品仍需要大量人类努力（作者坦言自己也在为此挣扎，并预期后续更强模型会改善）。
- **概念边界：** 「软件奇点」≠ 一般技术奇点，也不声称模型研究已进入完全递归自改进；文中自报倍数与占比受所在组织工具链、样本口径与叙事立场影响。
- **配图与外链局限：** `dots.png` 为「按语言引入年份对比表达同一组程序的字符数」，作者本人也称之为「不完美的代理指标（imperfect proxy）」；`planets.png` 中 `8.3 billion people` 标为 `potentially`，并非实际已会用 AI 构建可靠软件的人口统计。

## 对本知识库与机器人工程的关联

- 本库已有 Anthropic Claude Code 团队的多篇一手归档（代码评审、动态工作流、验证闭环、Scion 源码控制）及 [Anthropic Institute RSI 论述](../sites/anthropic-recursive-self-improvement.md)；本文补充了 **Claude Code 创建者对软件开发范式与规划周期坍缩的顶层框架**。
- 与机器人研发的对照（本库推论，非本文实验）：本文说明纯软件侧「写代码」摩擦已大幅下降，但在机器人工程里，仿真保真度、物理硬件安全认证、真机复位/测试、跨学科协作和系统集成对应着文中所说的「非纯编码约束」与「验证假设流程」——因此软件构建加速不会自动替代硬件与物理安全验证。

## 关键外链清单（按原文核对状态）

- 博客原文：https://borischerny.com/ai/2026/12/21/software-singularity.html（2026-12-24 HTTP 200）
- X 原帖：https://x.com/bcherny/status/2135160262756123032（2026-12-24 oEmbed / FxTwitter 核实）
- 历史奇点文献链接（原文末尾引用）：I. J. Good (1966)、Vernor Vinge (1993)、Ray Kurzweil (*The Singularity Is Near*)、Robin Hanson (*Economics of the Singularity*)。
- 仓库内已有对应归档：[anthropic_claude_code_review_2026-10-15.md](anthropic_claude_code_review_2026-10-15.md)、[anthropic-recursive-self-improvement.md](../sites/anthropic-recursive-self-improvement.md)、[anthropic-rattle.md](../repos/anthropic-rattle.md)。

## 对 wiki 的映射

- 新建概念页：[软件奇点（Software Singularity）](../../wiki/concepts/software-singularity.md)
- 互链存量页：[Agentic Coding 时代的软件工程基础](../../wiki/concepts/agentic-coding-software-fundamentals.md)、[Agent-first 软件工厂与 Harness Engineering](../../wiki/concepts/agentic-software-factory-harness.md)、[递归自改进（RSI）](../../wiki/concepts/recursive-self-improvement.md)、[Anthropic Rattle](../../wiki/entities/anthropic-rattle.md)
