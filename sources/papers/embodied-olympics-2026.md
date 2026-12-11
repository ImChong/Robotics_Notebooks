# Embodied Olympics：官方论文核对

- **类型：** paper
- **标题：** Embodied Olympics: Benchmarking Agentic Robots in Real-Time Competition
- **作者：** Chi Gui、Pingyue Zhang、Kangrui Wang、Changhe Chen、Qineng Wang、Zihan Wang、Yining Hong、Yuejiang Liu、Jiajun Wu、Guanya Shi、Ruohan Zhang、Manling Li
- **机构：** 西北大学、斯坦福大学、卡内基梅隆大学
- **原文：** [作者论文页](https://embodied-olympics.embodied-first-exam.ai/paper/) · [作者 PDF](https://embodied-olympics.embodied-first-exam.ai/assets/paper/embodied-olympics.pdf)
- **核对范围：** 作者版 PDF（71 页），正文 §1–6；重点复核图 3–4、图 9、附录 A–C 的赛制、工具权限、时钟、样本缺口，以及 D–I 的能力、竞技、工程、复赛与版本对照。
- **通读：** 已完成

## 原文与证据口径

1. **规模与赛制（§2、表 1、附录 A–B）：** 18 项、6 种仿真载体。冰壶和台球采用轮流赛制，网球和沙滩排球则是比赛但无奖牌的表演项目，两个分类不能互换。实时窗口内世界照常推进，得分后的复盘窗口另计。正式席观察不含球和对手真值，不代表私有练习也没有真值。
2. **指标与覆盖（§3、附录 C–E）：** 官方奖牌、决赛程序的复赛相对等级和对固定挑战者的得分不是同一口径。表 5 的 232 席位场次是同时有初末程序复赛的子集；不能将缺失复赛计为零或混入全季分母。
3. **更新归因（§4、附录 F–I）：** 先用固定 opponent 检验自身程序，再用两个选手相邻程序版本的交叉赛分解更新贡献。附录 I 明确双边归因是探索性分析，可能包含针对特定对手的改动，不能替代跨对手迁移测试。GPT-6.2 Astra 的 0.06→0.50 来自冻结版本对冠军软件的离线积分曲线，不是现场七局胜率。
4. **验证边界（§6）：** 只有仿真；少量比赛种子与标注器偏差限制外推。持续赛季改进同时包含额外开发用时。Fable 5.2 没有进入主持续赛季，但参加另设轮式足球七局系列。

对 wiki 的映射：[独立论文详情](../../wiki/entities/paper-embodied-olympics.md)。
