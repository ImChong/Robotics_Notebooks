# 国产具身大脑开源，刷新RoboDojo、RoboTwin 2.0纪录！平均成功率达GR00T N1.7的36倍

> 来源归档（blog / 微信公众号媒体报道）

- **标题：** 国产具身大脑开源，刷新RoboDojo、RoboTwin 2.0纪录！平均成功率达GR00T N1.7的36倍
- **作者：** 许丽思（编辑：漠影）
- **公众号：** 机器人前瞻
- **类型：** blog（第三方科技媒体报道与采访，非论文或官方技术文档）
- **原创声明：** 原创（页面标注 `Original 许丽思 机器人前瞻`）
- **原始链接：** https://mp.weixin.qq.com/s/x2KCGyzzD-Ggqfs5Lys7Ag
- **发表日期：** 2026-12-31 08:30（+08:00，`ct=1798677000`）
- **入库日期：** 2026-12-31
- **原文获取方式：** 通过 Orca 内置浏览器直接打开原页，无验证码拦截，提取 `#js_content` 完整正文与元数据（约 4,706 字符，正文无外部超链接）。文中含 1 段 01:30 视频与多张配图（架构图、SynapMem 图、不确定性信号图、夹爪摘葡萄、技术报告表 15），本次仅读取文字与图注，未下载视频与图片像素。
- **核对范围：** 已通读导语与 01–04 全节，并对照本库既有 [72 页技术报告归档](../papers/alphabrain-2-technical-report-202612.md)、[项目页核验](../sites/alphabrain-2.md) 及本次直接核查的 `arXiv:2612.45040`、[`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](../repos/alphabrain2_0_robocasa365.md)、Hugging Face `AlphaBrain2` 端点与公开榜单页面逐项核对。
- **通读：** 已完成
- **一句话说明：** 机器人前瞻基于智平方 AlphaBrain 2.0 技术报告及副总裁莫磊采访的媒体报道，概括四层类脑架构、Harness-Friendly 外部引导、SynapMem 记忆、评测结果与真实岗位数据回流策略；其中“同步开源模型”、arXiv 状态及部分榜单/商业表述与一手核查存在显著边界差异。

## 开源 / 项目页核查（步骤 2.5）

- 正文无外部超链接；对应一手项目为智平方 **AlphaBrain 2.0**（官方项目页 <https://alphabrain2.ai2robotics.com/>）。
- **核查结论（2026-12-31）：部分开源（仅评测推理代码公开，权重未公开匿名可下）** — 公开仓库 [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365)（commit `ed90710053`，2026-12-24）提供 **RoboCasa365 eval-only** 推理与评测代码；但无训练代码，也无 RoboTwin / RoboDojo / AlphaBot 2 发布。脚本指向的 Hugging Face 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365`（及检索可见的 `AlphaBrain2/RoboTwin`）匿名 HTTP 请求均返回 **401**。

## 原文结构与核心论点（报道与采访表述）

1. **导语与团队背景：** 结合 OpenAI 展示 GPT 机器人操作能力与“大睡理论”讨论，引出智平方 X-Lab 发布 AlphaBrain 2.0 技术报告并称“同步开源模型”；介绍创始人兼 CEO 郭彦东（曾任微软总部研究员、小鹏汽车与 OPPO 首席科学家）及团队背景（“超过六成成员本科毕业于清华、北大、港科大或海外顶尖高校，含清华姚班、北大图灵班，多位获 IROS/ICRA 最佳论文荣誉”）；称整体错误率较上一代下降 40%。
2. **01 节（单机智能 + Harness-Friendly）：** 副总裁莫磊强调工厂网络波动、云端推理耗时抖动及端侧算力/功耗约束，主张机器人需独立单机智能，并把 GPT 等通用模型当作按需“呼叫中心”。介绍 AlphaBrain 2.0 预训练阶段接受四种外部引导（文字指令、画面目标点、夹爪三维位姿、目标效果图）；称同时加入三种空间提示后单次推理中位耗时变化不到 1%。
3. **02 节（四层类脑架构与演化）：** 回顾智平方 2023-06 选定端到端 VLA 路线及 AlphaBrain 1.0 四代演进：RoboMamba（NeurIPS 2024）→ FiS-VLA → Video2Act → NeuroVLA（称运动抖动降 75% 以上、反射响应 <20 ms）。2.0 增加“海马体” **SynapMem**（约占总参数 1.6%，先读后写固定快权重；历史拉长至约 2.4 小时延迟与峰值显存稳定；计数/遮挡/模仿任务成功率达无记忆基线两倍多），并介绍内生置信度评估机制、探索性 SNN 动作头及“端侧递归自我进化（RSI）”。
4. **03 节（评测数字与真实场景数据闭环）：**
   - RoboTwin 2.0：50 任务，常规 4746/5000 = 94.92%，随机 4576/5000 = 91.52%，平均 93.22%（“接近 π0.5 的 2 倍”）。
   - RoboDojo：42 任务、6300 次仿真，综合得分 50.87、五维平均成功率 46.83%（“是英伟达 GR00T N1.7 的 36 倍”）；泛化测试从 68.50 降至 66.93（降 1.57 分，比报告第二名高 16.01 分）。
   - 商业场景：称 2026 年 11 月深圳 APEC 新闻中心 7 台爱宝机器人连续工作 7 天制作超 1 万杯饮品；另有生物医药洁净车间试管操作、工业产线电路板上下料。数据回流策略为新场景前三个月全量回流，后期转事件触发式回流（异常与人工介入）；迭代模式为“端侧小迭代、云端大迭代”。
5. **04 节（结语）：** 莫磊认为模型榜单领先可能只维持几周，壁垒在于软硬件协同、工程化、规模化交付与真实场景数据闭环。

## 本库逐项核对（区分媒体转述与一手证据）

| 报道表述 | 核对结论 | 一手来源 / 核验依据 |
|---|---|---|
| “发布技术报告，并同步开源模型” | **不准确 / 过度概括**：① arXiv 预印本 `2612.45040`（2026-12-28 提交）已被 arXiv 管理员移除（`/pdf/2612.45040` 返回 404）；② GitHub 虽已公开 [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](https://github.com/AlphaBrainGroup/AlphaBrain2_0_RoboCasa365)（2026-12-24），但仅限 **RoboCasa365 eval-only 推理评测**，无训练代码；③ HF 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365` 与 `AlphaBrain2/RoboTwin` 匿名访问均返回 **HTTP 401** | 2026-12-31 实测 `arxiv.org/abs/2612.45040`、`gh api`、`huggingface.co` HTTP 状态 |
| “刷新 RoboDojo、RoboTwin 2.0 两大榜单同类模型纪录” | **截至 2026-12-31 属作者自评，公开榜未查得条目**：① RoboTwin 2.0 的 `4746/5000=94.92%`、`4576/5000=91.52%`、均值 `93.22%` 与技术报告表 15 一致，但 `robotwin-platform.github.io/leaderboard` 静态页未含 AlphaBrain；② RoboDojo 的 `50.87 / 46.83%` 与报告表 16 一致，但 `robodojo-benchmark.com` 前端 bundle 未含 AlphaBrain（且官方 verified 榜需开源与云重跑）；③ 亦未见 `robocasa.ai/leaderboard.html` 收录 | 技术报告表 15/16（既有归档）与 2026-12-31 实测榜单页面 |
| “平均成功率达到英伟达 GR00T N1.7 的 36 倍” | **推算口径待核**：按 `46.83% / 36 ≈ 1.30%`，报道未给出 GR00T N1.7 在同协议下的具体绝对值、配置与来源，不能当作 RoboDojo 官方 verified 对比；对照 RoboCasa365 公开提交（2026-12-10），GR00T N1.7 三项加权约 `29.78%`（Atomic-Seen 65.4%、Composite-Seen 13.5%、Composite-Unseen 6.0%），不同基准差距不可跨榜外推 | [RoboCasa365 GR00T N1.7 提交 JSON](https://github.com/AlphaBrainGroup/leaderboard/blob/main/submissions/standard/gr00t_n1.7_2026_12_10.json)（仅作口径提示） |
| “同时加入三种提示耗时变化不到 1%” | **与报告数量级一致**：报告表 20/§7 记载三类空间条件合并约 `1.01×` 单次调用延迟（自生子任务另为 `2.20×`） | [技术报告归档](../papers/alphabrain-2-technical-report-202612.md) |
| “SynapMem 约 1.6% 参数，2.4 小时延迟与显存稳定” | **数值近似但需补全前提**：`76M / 4.8B ≈ 1.58%`；`16,384` 次调用按名义 `30 Hz`、16 步/次折算约 `2.43 h`。但单步调用延迟约为无记忆基线的 **1.96×**（并非无额外开销），且图 30 是单卡系统测时而非真机连续 2.4 h 任务成功；此外公开的 RoboCasa365 推理配置 **`memory.enabled = false`**，改用 `sparse12` 稀疏帧历史 | 技术报告归档与 `eval_configs/config.inference.json` |
| “低于 20 毫秒反射响应 / 探索脉冲神经网络动作头 / 端侧 RSI” | **跨代混写风险**：`<20 ms` 反射源自前代 [NeuroVLA](../../wiki/entities/paper-neurovla.md)（独立论文，开源于 `AlphaBrainGroup/AlphaBrain`），并非 4.8B AlphaBrain 2.0 端到端时延；SNN 在报告 §4.4.2 仍为探索性变体；“端侧 RSI”与“错误率较上一代下降 40%”未在报告中找到对应完整定量评测协议 | [技术报告归档](../papers/alphabrain-2-technical-report-202612.md)、[项目页核验](../sites/alphabrain-2.md) |
| “APEC 7 台爱宝机器人 7 天超 1 万杯”“洁净车间/产线部署”“前三个月全量回流后转事件触发”“团队背景与 CEO 履历” | **报道/公司自述**：均来自采访或企业披露，无第三方审计报告或公开技术协议佐证，wiki 仅作背景注记，不作实测结论 | 本文原文（机器人前瞻，2026-12-31） |
| 笔误备注 | 原文出现 `SynapMe`（漏 `m`）与 `据智介绍`（漏 `平方`） | 本文原文逐字核对 |

## 对 wiki 的映射

- [AlphaBrain 2.0（唯一主实体节点，不重复建页）](../../wiki/entities/paper-alphabrain-2.md)
- [NeuroVLA（前代脑启发 VLA）](../../wiki/entities/paper-neurovla.md)
