# MiniMax Code: Harness Engineering for Agent Efficiency

- **类型：** 技术报告（预印本）
- **arXiv：** [2612.13801](https://arxiv.org/abs/2612.13801)（2026-12-08 提交）
- **机构：** 稀宇科技（MiniMax）
- **作者：** MiniMax Code 团队（含 Bowen Mao、Shijie Xie 等 42 位作者）
- **arXiv：** [2612.13801v1](https://arxiv.org/abs/2612.13801v1)（提交日 2026-12-08）
- **原文：** [arXiv HTML](https://arxiv.org/html/2612.13801v1) · [arXiv PDF](https://arxiv.org/pdf/2612.13801) · [英文 PDF（GitHub）](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/MiniMax_Code_Technical_Report.pdf) · [中文 PDF（GitHub）](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/MiniMax_Code_Technical_Report_ZH.pdf)
- **项目页：** <https://code.minimax.io/about>
- **代码：** <https://github.com/MiniMax-AI/minimax-code>
- **补充解读：** [AI游民谢世杰公众号拆解（Bunny 核心机制，2026-12-24）](../blogs/wechat_ai_nomad_shijie_minimax_bunny_2026-12-24.md)
- **核对范围：** 固定提交的英文 PDF（53 页，正文 §§1–9，附录 A–F；重点复核表 15、质量门槛、附录 D.2 与 F.2），并于 2026-12-30 追加核对 `arXiv:2612.13801v1` HTML 中的 §§3.5（表 6）、4.1–4.4（表 8/9/10）与 §8.2 局限性。中文 PDF 为补充入口。
- **补充解读（2026-12-10）：** [共作者公众号](../blogs/wechat_ai_youmin_shijie_minimax_bunny_2026-12-10.md)；核对附录表26的45组敏感性、图13/20/21–22、表10六组搭配。共享窗口 G8/G3 在 K=5 的质量 13/16 vs 15/16；六个 Bunny 单元五个 Write+sw=0，单窗 8.03–16.83 min；反配超94% token仍在M4上。
- **通读：** 已完成

## 核对摘记

- §2 定义按整个测试集的可验收工作与消耗计量效率；价格加权和原始 token 不可混为一谈。
- §§3–5 给出上下文、协调与复用机制；三层证据强度不同，后两层不能从 token 实验直接推导。
- §3.5（表 6，适配版 BEAM 1M，8 段对话 / 144 题，M3.1-Flash）将软压缩从 `0.95 L_max` 降至 `0.6 L_max` 且开启按需原文检索时，主请求成本从 `1.03×` 降至 `0.74×`（较同配 `0.95 L_max` 降 28%、较默认压缩 `1.00×` 降 26%），计入后台压缩的综合成本为 `0.77×`（降 23%），均值 `0.65`（关闭检索回落至 `0.47`）。
- §4.1–4.3（表 9，24 题 × $K\in\{3,5\}$，384 次运行）给出 Bunny 的 4 项注意力机制与 45 组人因参数敏感性网格：Example A 下注意力折算比在 $K=3$ 为 `0.352×–0.803×`、$K=5$ 为 `0.316×–0.667×`（零符号反转），而共享会话批处理 G8 在 $K=3$ 膨胀至 `2.055×`、$K=5$ 降至 `0.364×`。§4.4（表 10，111 题 × 4 轮）比较 6 组 M4/Flash 主从搭配（`0.23×–0.45×`，反向角色分配升至 `1.08×` 且 `Q=0.654`）。
- §6.5、附录 D.2 给出相同 M4 检查点以及快照和完整回合的评分；同一模型并不意味着各框架的默认执行策略一致。
- §8.2 明确跨工作负载外推、注意力为**文本与模拟用户折算而非真人秒表计时**、非劣效边界多数未预注册、以及复用层缺乏配对反事实证据。`arXiv:2612.13801v1` 正文未包含公众号补充的 `Inbox/Outbox`、`L0/L1/L2`、`LongMemEval-S` 或 `NBER w35275` / `ConPact` / `CooperBench` / `2609.12205` 引用。
