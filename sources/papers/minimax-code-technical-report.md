# MiniMax Code: Harness Engineering for Agent Efficiency

- **类型：** 技术报告（预印本）
- **arXiv：** [2612.13801](https://arxiv.org/abs/2612.13801)（2026-12-08 提交）
- **机构：** 稀宇科技（MiniMax）
- **作者：** MiniMax Code 团队（Bowen Mao, Canyu Cai, ..., Shijie Xie / 谢世杰, ..., Zijie Han；详见 arXiv 元数据与附录 A）
- **原文：** [arXiv PDF](https://arxiv.org/pdf/2612.13801) · [英文 PDF](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/MiniMax_Code_Technical_Report.pdf) · [中文 PDF](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/MiniMax_Code_Technical_Report_ZH.pdf)
- **项目页：** <https://code.minimax.io/about> · [Bunny 文档](https://code.minimax.io/docs/bunny/overview)
- **代码：** <https://github.com/MiniMax-AI/minimax-code>
- **核对范围：** 固定提交的英文 PDF，53 页，正文 §§1–9，附录 A–F；重点复核表 6（§3.5 BEAM 1M 压缩与检索）、表 9 与表 26（§4.3 注意力基准与 45 组敏感性网格）、表 10（§4.4 主从配对成本）、表 15、质量门槛、附录 D.2 的完整回合及 F.2 的配对评测。中文 PDF 为补充入口。2026-12-30 补充核对 arXiv:2612.13801 元数据并与公众号解读交叉比对。
- **通读：** 已完成

## 核对摘记

- §2 定义按整个测试集的可验收工作与消耗计量效率；价格加权和原始 token 不可混为一谈。
- §3.5（表 6、图 13）：将异步软压缩阈值由 `0.95 L_max` 降至 `0.6 L_max` 并开启按需检索后，适配 BEAM 1M 子集（8 对话、144 题、M3.1-Flash）主请求成本 `1.00× → 0.74×`（含后台压缩开销总成本 `0.77×`，−23%），均分 `0.47 → 0.65`；关闭检索跌回 `0.47`。报告注明不可直比公开 BEAM 榜单。
- §4.1（Bunny 协调器架构）：协调器独占任务生命周期工具（create/send/cancel/stop/summarize）与关闭权，移除浏览器/手机/桌面重工具，仅经 `send_to_user` 输出；维护跨压缩的 ≤500-token 活跃约束账本；高风险人工介入收窄为 login / payment / submission 三道边界；最多 20 并发 FIFO 排队；超 4,000-token 回复截首尾 800-token 并附原文指针。
- §4.2–4.3（表 9、表 26、图 20）：24 题（16 二元 + 8 GDPval）× 16 条件（$K \in \{3, 5\}$，384 次原生评估）。全部 4 组 Bunny 核心对照在 45 组读写/切换速率参数下 `100% < 1.0`（0 反转）；`Write+sw` 在 6 个 Bunny 单元中 5 个为 `0.00 min`（单窗对照 `8.03–16.83 min`）；跨并发 $A_{K=5}/A_{K=3}$ 为 `0.893×–1.300×`（对照 `1.445×–2.392×`）。共享会话 G8/G3 在 $K=3$ 为 `2.055×`（`78,781` vs `35,927` tokens，均 15/16），在 $K=5$ 为 `0.364×`（`33,413` vs `88,191` tokens，二元 13/16 vs 15/16）。
- §4.4（表 10、图 21–22）：111 题 × 4 轮配对，M4 协调器 + Flash 执行者将公开 API 目录价成本压至 `0.23×–0.45×`（较 `M4 High + M4 Medium` 的 `12.87` 元/题省 55%–77%），均分 `0.676–0.689` vs `0.700`（点估计，不宣称等效）；反配 `DeepSeek-V4.1-Flash-1017 High + M4 High` 超过 94% token 仍落在 M4 上，成本 `1.08×`、均分降至 `0.654`。
- §6.5、附录 D.2 给出相同 M4 检查点以及快照和完整回合的评分；同一模型并不意味着各框架的默认执行策略一致。
- §8 讨论跨工作负载的外推、注意力的代理指标和复用层证据不足；不可视为生产环境的独立有偿实测。
