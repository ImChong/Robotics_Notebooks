# Terminal-RSI：从验证轨迹重写到终端智能体策略精炼

- **类型：** arXiv 预印本
- **作者：** Junyao Yang、Zongxia Li、Yucheng Shi、Zhongzhi Li、Ruhan Wang、Ruiwen Zhou、Haitao Mi、Shuicheng Yan、Leowei Liang
- **机构：** 腾讯混元前沿团队（Tencent Hy Frontier）、新加坡国立大学、马里兰大学学院公园分校、佐治亚大学、印第安纳大学（以论文首页为准）。
- **版本：** 2026-10-15 首稿；2026-10-30 修订 v3。[摘要](https://arxiv.org/abs/2610.22192v3) · [HTML](https://arxiv.org/html/2610.22192v3) · [PDF](https://arxiv.org/pdf/2610.22192v3)
- **项目页：** [作者项目页](https://jyyang26.github.io/terminal-rsi/)（流程、结果与案例）
- **代码：** [公开 RPR 配方与框架](https://github.com/jyyang26/Terminal-RSI)，见[源码归档](../repos/terminal-rsi.md)。
- **权重：** [Terminal-RSI-27B](https://huggingface.co/Teriminal-RSI/Terminal-RSI-27B/tree/dcee3ff8a4e59c8c852852f0cbdbe708e5ecd276)
- **核对范围：** arXiv v3 PDF 正文 §§1–5 和附录 A 起：轨迹准入、价值估计、训练配置、主表、案例与目录证据限制；项目页及发布记录用于交叉核查，不替代全文。
- **通读：** 已完成

## 摘录与映射

1. §2.1：RSR 只把重新执行通过且未将引导信息泄入训练上下文的轨迹纳入监督，更新 actor；RPR 启动时先让 critic 适配，再更新两者。对 wiki 的映射：[权重级有界迭代](../../wiki/entities/paper-terminal-rsi.md)。
2. §§2.2–2.4：FDR 和 SPR 在回合终结后计算，粒度更细不代表中途每步奖励。TB-GAE 的性质建立在相同的保留前缀、价值和轨迹边界上；不能用公式证明报告检查点采用了某一配置。对 wiki 的映射：[PPO](../../wiki/methods/ppo.md)。
3. §3 及附录 A/E/F：主表复评均值不是 pass@3；四榜宏平均排除 LHTB 和 SWR100。作者单列历史直接 PPO，对照不等总算力。案例评分无法证明测试未覆盖的架构约束。对 wiki 的映射：[递归自我改进](../../wiki/concepts/recursive-self-improvement.md)。
