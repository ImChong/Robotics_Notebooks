# GEN-1.6：加速具身基础模型预训练 | GEN-1.6: Accelerating Pretraining

- **原文：** [Generalist 官方技术博客](https://generalistai.com/blog/gen-1.6)，Generalist Team，2026-12-08。
- **通读：** 已完成
- **核对范围：** 正文、图 1、Next Steps、引文与参考资料；并查看官网[图 1 的绘图脚本](https://generalistai.com/assets/pages/blog/gen-1.6/assets/error-plot.js)（SHA-256：`e1a5d3137235d346fb08507606856c63f0d78a4669fee3365f2284adb620efc2`）。脚本只画图，不是模型代码。
- **数据口径：** 正文称 GEN-1.6 用 GEN-1.5 的 1.4% 预训练算力，历时一天而非八个月；平均误差降低 15%、多模态记忆 3.2 倍，长上下文检索达 99%（此前模型 20%）。图 1 脚本绘制的是固定验证集的下一动作预测误差，GEN-1.5 与 GEN-1.6 分别为 9.395 与 6.747（单位 10⁻³）；没有足够定义将该图的相对降幅等同于正文平均值。图中 GEN-1.6 横轴约 10 月 20 日为脚本放置点，不是公告发布日期。
- **发布范围：** 正文仅说明 Early Access Partners 可访问并提供 [API 候补入口](https://generalistai.com/waitlist)；未公布可下载模型权重、训练代码或评测集。
