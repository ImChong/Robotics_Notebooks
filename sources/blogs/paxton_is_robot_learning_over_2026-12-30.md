# Is Robot Learning Over?

- **标题：** Is Robot Learning Over? — Some thoughts on “agentic robotics” and what it means for the rest of us
- **作者：** Chris Paxton（Agility Robotics AI 创新负责人、RoboPapers 联合主理人；此前任职 NVIDIA、Meta FAIR、Hello Robot）
- **专栏：** It Can Think!（Substack）
- **原文：** https://itcanthink.substack.com/p/is-robot-learning-over
- **发布时间：** `2026-12-30T20:29:17Z`（Substack HTML `datePublished`；折合北京时间 2026-12-31 04:29）
- **类型：** 行业/研究观点长文（非同行评议论文、非新实验报告、无配套代码仓）
- **核对日期：** 2026-12-31
- **核对范围：** 通过浏览器完整读取 Substack 正文（引言、§1–§4 全部小节、图注、评论区概览）与 HTML 元数据（发布时间及全部 23 条正文外链）；抽查核验关键一手引述入口（Dyna-1 官方研究页、Thinking Machines Tinker 页、Max Simchowitz 原文、Anthropic *Evidence from scaling agents at Anthropic*），并对照本仓库已入库的 SuperMimic、RoboColosseum、Robocurve、π₀.₅、Ora、DreamCan、Dream-1 与 Kyle Vedder 观点页。X 原帖链接（Isaac 0.5、Cortex、olivercameron、ravisparikh、chris_j_paxton）未直读正文；Burden et al. (2024) *Science Robotics* PDF 仅探测到可访问响应头（HTTP 206），未通读全文；`R3DIANCE/blood-physics` 因 GitHub API 限流未拉取元信息。
- **通读：** 已完成
- **开源状态：** 不适用（观点长文，无配套开源代码或数据集）
- **中文转译来源：** [SourceMind 微信公众号编译稿（2026-12-31）](wechat_sourcemind_chris_paxton_is_robot_learning_over_2026-12-31.md)
- **沉淀到 wiki：** [Chris Paxton：机器人学习走到头了吗？](../../wiki/entities/article-paxton-is-robot-learning-over.md)

## 为什么值得保留

- 在 2026 年底“通用前沿大模型在多形态机器人公开榜上领先”的讨论背景下，从一线真机部署与论文播客双重视角，系统拆解 **为什么基础模型正在吞噬基础抓放** 以及 **为什么机器人学习在可靠性、效率、传感、硬件与评测层远未结束**。
- 将“演示跑通”与“商业可用”之间的核心指标明确表述为 **time to a useful policy**（拿到真正能减少人工、产生经济回报的策略所需时间），并结合连续 20 步乘积（$0.99^{20} \approx 81.8\%$）与 Dyna-1 高成功率统计验证成本给出可操作的工程直觉。
- 与本库已有的 [Kyle Vedder 观点文](vedder_end_of_robot_learning.md) 与 [AiWang/36氪 OpenAI 重组评论](36kr-aiwang-openai-robotics-reorganization-20261121.md) 形成直接对话，构成 2026 年末具身智能路线之争的一组互补锚点。

## 原文结构与核心论点摘录

### §1 为什么机器人学习“可能走到头了”

- **API 化与参数膨胀**：Generalist、Dream Labs、Physical Intelligence 等开始提供模型 API；文中举例 Perceptron Isaac 0.5（36B 参数）与 Embo Cortex（35B 参数）说明模型向云端大参数迁移（这两条 X 原帖未独立直读）。若部署端受限于机载 Orin / Thor，API 化可降低 ML Ops 负担，但也让专注机器人底座的创业公司直接面对 OpenAI / Anthropic / Google 的算力与低切换成本竞争。
- **空间推理并非机器人独有**：在底层控制就绪后，大量抓放评测退化为自由空间中的 6DoF 位姿预测，与 3D 建模（Blender）、计算机操作、视频理解共享三维空间理解能力。
- **不要押注技术停滞**：引用 Anthropic *Evidence from scaling agents at Anthropic*（2026-12-15）与 Robocurve 评测进展，指出押注专用模型往往看似在押注 scaling 失效。

### §2 为什么机器人学习“远未走到头”

- **榜单快照与未解灵巧操作**：文中称截至 2026-12-28，RoboColosseum 公开榜前 20 名中有 7 个属于机器人/非前沿 LLM 模型（Dream-1、FLUX3、Ora、DM1-flash、π₀.₅、Frost Stoat、LingBot VLA），合计参数量作者估计不到榜首 Astra 6.2 的十分之一（动态榜单快照，不作长期定论）。
- **机器人强化学习（RL）仍未解**：呼应 Kyle Vedder 将其称为“最后一个研究议程”；区分 **神经仿真（世界模型）** 与 **传统仿真（LLM 根据数据搭任务环境）** 两条路，作者预计短期走向类似自动驾驶的混合方案。
- **训练效率仍有巨大捷径**：引用 CoRL 2026 最佳会议论文 SuperMimic（arXiv:2610.28480）摘要数字（单卡 3 小时超过 128 卡 7 天基线、GPU 小时数降至千分之一以下、129,514 条训练动作失败 25 vs 179、双卡 9.8 小时零失败），强调 **time to a useful policy** 才是部署瓶颈。
- **数据缺口与传感器盲区**：强调 π₀.₅ 发布逾一年仍在榜单中坚挺，可能源于 10,000+ 小时多源高质量真机数据；指出当前以视觉为中心的 VLA 更像互联网时代产物，人类复杂操作高度依赖触觉与力觉。
- **硬件短板**：人类能耗更低、力量体重比极高，硬件仍是机器人难以在经济活动中全面替代人类的长期约束。
- **专用模型、推理与任务定义**：引用 Amazon FAR 的 Ora（约 9B，基于 Qwen 3.5，交替动作与推理 token 并以 RL 微调，去掉了流匹配动作专家），以及蟑螂约百亿突触依赖特化硬件省算力的生物学类比；另引用 DreamCan 的视觉推理 rollout，指出“如何逐步推理与定义任务”在小模型上同样能产出可缩放方法。
- **高成功率区间的评测瓶颈**：以 Dyna-1（24 小时 850+ 餐巾、99.4% 成功率、约 60% 人工速度、零人工干预）为例，强调四个指标缺一不可，且在统计上区分 99.4% 与假设的 99.95% 需要极大量真机试验，独立评测机构至关重要。

### §3–§4 综合判断与终局条件

- 提出三点综合：前沿大模型会持续变强；从头训练下一代机器人基础模型正远离多数中小团队；但机器人与机器人学习仍留有大量未解问题。
- 创业与研究护城河：**面向具体场景的大规模高质量数据采集（含定制传感器）**、**“机器人版 Tinker”工业微调工具链**、**真机→仿真→现场的高效学习闭环**。
- **自动化研究 / RSI 边界**：若 AI 智能体能独立在现实世界设计实验、传感器、硬件与算法并指挥采数，连数据护城河也会被打破；作者自述“我们都在赌 RSI 会在某个地方停下来，或足够漫长让当下的工作有意义”。
- **现实押注**：未来十年大部分时间里，从前沿模型在未见任务上达到 80%–90% 走到真正好用的真机部署，仍是艰巨的科学与工程问题；眼下可行配方是 Ultra、Dyna、Walden 等公司在真机上规模化运行 DAgger（人工纠错回流数据）。

## 关键一手外链核查记录（2026-12-31）

| 原文引用 | 地址 | 核查状态与事实摘要 |
|---|---|---|
| Dyna-1 官方发布页 | https://www.dyna.co/research/dyna-1 | **已读关键段落**（页面标注 `Date: June 2025`）：确载 `850+ napkins`、`24-hour run`、`99.4% success rate`、`~60% of human speed`、`zero interventions`。属于厂商自报单任务长时跑测，非跨任务独立盲测。 |
| Thinking Machines Tinker | https://thinkingmachines.ai/tinker/ | **已读首页摘要**：定位为“训练/微调自有模型的 API 基础设施”（*Frontier-grade infrastructure for training your own models*），并非现成机器人平台；Paxton 借此做“机器人版微调工具”类比。 |
| Max Simchowitz 博文 | https://muchnoise.substack.com/p/was-robot-learning-a-fake-problem | **已读开头与元数据**（`2026-11-30`，*Much Ado About Noising*，标题 *Was Robot Learning a Fake Problem?*）：核实作者与日期；未通读全文。 |
| Anthropic Institute 报告 | https://www.anthropic.com/institute/scaling-agents | **已读导语与目录**（`Dec 15, 2026`，*Evidence from scaling agents at Anthropic*）：报告 Anthropic 内部 8 个月多智能体协同科研观察；非机器人部署基准。 |
| Kyle Vedder 博文 | https://vedder.io/misc/end_of_robot_learning.html | 本库已有完整通读归档：[vedder_end_of_robot_learning.md](vedder_end_of_robot_learning.md)。 |
| RoboColosseum | https://robocolosseum.ai/ | 本库已有论文与站点归档：[robocolosseum_arxiv_2611_02497.md](../papers/robocolosseum_arxiv_2611_02497.md)、[robocolosseum.md](../sites/robocolosseum.md)。实时榜单动态变化。 |
| SuperMimic | https://arxiv.org/abs/2610.28480 | 本库已有论文与奖项报道归档：[supermimic_arxiv_2610_28480.md](../papers/supermimic_arxiv_2610_28480.md)、[corl-2026-supermimic-award.md](../sites/corl-2026-supermimic-award.md)。注：129,514 动作属训练动作覆盖率，非未见动作泛化。 |
| Amazon FAR Ora | https://ora-omni.github.io/ | 本库已有站点与源码归档：[amazon-far-ora.md](../sites/amazon-far-ora.md)、[amazon-far-ora-roma.md](../repos/amazon-far-ora-roma.md)。 |
| π₀.₅ | https://arxiv.org/abs/2504.16054 | 本库已有论文归档：[pi05_reading_arxiv_2504_16054.md](../papers/pi05_reading_arxiv_2504_16054.md)。注：Paxton 文中称“2025 年初”，arXiv ID 对应 2025 年 4 月。 |
| DreamCan | https://dreamcan.github.io | 本库已有论文与站点归档：[dreamcan_arxiv_2610_24981.md](../papers/dreamcan_arxiv_2610_24981.md)、[dreamcan.md](../sites/dreamcan.md)。 |
| Dream-1 | https://dreamlabs.ai/research/dream-1/ | 本库已有站点归档：[dream-labs-dream-1.md](../sites/dream-labs-dream-1.md)。 |
| Robocurve | https://robocurve.org/ | 本库已有站点归档：[robocurve-org.md](../sites/robocurve-org.md)。 |
| SayCan / Code as Policies | https://say-can.github.io/ · https://code-as-policies.github.io/ | 本库已有实体页：[paper-saycan.md](../../wiki/entities/paper-saycan.md)、[paper-pai-2209-07753-codeaspolicies.md](../../wiki/entities/paper-pai-2209-07753-codeaspolicies.md)。 |
| Isaac 0.5（36B）/ Cortex（35B）等 X 帖 | `x.com/perceptroninc/...` · `x.com/EmboAI/...` | **未直读原帖**；参数量仅按 Paxton 文中陈述记录，待官方技术报告发布后再独立核实。 |
