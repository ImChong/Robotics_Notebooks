# Robota 家族仓库：Robota-PD 子项目核查

- **仓库：** https://github.com/robota-ai/robota
- **模块范围：** [robota-pd/ 固定提交 ad2f097f](https://github.com/robota-ai/robota/tree/ad2f097fadf39ae9c083cf819ff02ea53b850b02/robota-pd)
- **核对日期：** 2026-12-31
- **许可：** 总仓库 LICENSE 为 Apache-2.0，仅覆盖实际已发布内容，不证明未来权重/PD 实现同许可。
- **已公开：** robota-pd/README.md、assets（项目横幅、按钮 SVG、方法与结果图）。README 发布说明明确代码和训练脚本 coming soon；PD 子树没有 Python/可运行推理或训练入口，未见权重。
- **边界：** Robota-PD（arXiv:2612.46308）独立论文，区别于 Robota-RSI（arXiv:2612.13193，固定模型、改变 harness）和 Robota-Embed（arXiv:2610.19495，嵌入检索）；共享家族仓库不构成可复现 PD 实现。
- **源码时序图：** 不适用；不能按论文推测伪造软件运行时路径。

[项目归档](../sites/robota-pd.md) · [论文归档](../papers/robota_pd_arxiv_2612_46308.md)


- **2027-01-02 复核：** git ls-remote main = ad2f097fadf39ae9c083cf819ff02ea53b850b02，与12月31日核查的固定提交一致；实际重新读取 PD README，按钮及 Release 声明仍为 code coming soon。保留已通读论文的状态，并不将共享 repo 标为已发布可运行 PD。README 对 outcome 表的简化依旧与论文 Eq.(5)/(8) 不一致，采用论文及项目页明确描述。
