# LightningMoBA：动态路由、KV 优先执行与运行时流水线｜Accelerating Mixture of Block Attention via Dynamic Routing, KV-Centric Execution and Runtime Pipelining

- **原文：** [arXiv:2611.26268v1](https://arxiv.org/abs/2611.26268v1) · [HTML](https://arxiv.org/html/2611.26268v1) · [PDF](https://arxiv.org/pdf/2611.26268v1)
- **作者 / 机构：** Yingqi Shi、Junru Lu、Yun Liu、Di Yin、Xing Sun；腾讯优图实验室（Tencent Youtu Lab）。
- **版本：** arXiv v1，2026-11-19 提交。
- **官方实现：** [Tencent/LightningMoBA](https://github.com/Tencent/LightningMoBA) · [源码归档](../repos/lightningmoba.md)。
- **核对范围：** v1 PDF 共 33 页；正文 §§1–5、可复现声明与附录 A–G，核对路由公式、稀疏元数据/合并伪代码、评测协议、预算与系统消融。
- **通读：** 已完成

| 锚点 | 核对摘要 |
|---|---|
| §3 与附录 E、G | 动态阈值路由输出可变块数；按查询头和 KV 块聚合 CSC，拆高扇出列，按 Q-CSR 合并局部 softmax。 |
| §4.2、表 1–2 | Top-16 平均保留预算下，五检查点的 RULER 生成循环加速 1.20–1.60×；训练另是 Qwen3-4B 的 100 步对照，使用适配的反向实现。 |
| §§4.3–4.4、表 3–10，附录 B–D | 同后端下 Top-16 加速主要来自执行重排；核级、完整注意力设备路径、完整生成循环是三种计时范围。64K 的 Top-16 比较五模型均有质量回落；平均分上涨不代表各点胜出。 |

## 对 Wiki 的映射

- [LightningMoBA 论文节点](../../wiki/entities/paper-lightningmoba.md)
