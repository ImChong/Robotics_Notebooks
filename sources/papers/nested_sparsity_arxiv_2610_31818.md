# Nested Sparsity for Scalable Pretraining and Continual Learning

- **类型：** arXiv 预印本
- **作者：** Tianzhe Chu、Druv Pai、Yi Ma
- **机构：** 香港大学、加州大学伯克利分校
- **版本：** 2610.31818v1，2026-10-22
- **原文：** [arXiv](https://arxiv.org/abs/2610.31818v1) · [PDF](https://arxiv.org/pdf/2610.31818v1)
- **项目：** [Nestor](../sites/nestor.md)
- **代码：** [Ma-Lab-Berkeley/Nestor](../repos/nestor.md)
- **核对范围：** PDF 正文 §1–6、附录 B 架构、C 实验与消融、D 优化参数和 E/F 的算力及理论适用条件；对应图 1–4、表 3–8。
- **通读：** 已完成
- **核对日期：** 2026-12-01

## 核对要点

- 每个 block 在入口做一次 top-k 列路由并在块内复用。列内注意力参数与因果子序列都依列而定，层内另有私有与共享 MLP 专家，不是仅对 attention map 做稀疏近似。
- 论文表 3：1B 名义活跃参数、DCLM 50B token、约 3.49 PFLOP/s-days 的口径下，Nestor 2.571 vs MoE 2.592。匹配损失的 1.22×（MoE）、4.1×（dense）来自拟合交点，不是 wall-clock 提速。
- §4.1：在四个域分别训练 0.5B token、冻结两种稀疏模型路由参数；无 replay 时 Nestor 遗忘量较 MoE 平均低 3%，加入 25% 预训练数据重放后低 5%。遗忘量是旧域交叉熵增量，不是下游准确率。
- 表 7–8：1B 档、64k 下作者 FLOPs 核算为 MoE 的 0.821；等 FLOPs、增加新文档时 held-out loss 差为 −0.058 nats；同 token 口径必须另报。
- 分层潜结构下的理论结果不是一般分布的无遗忘保证；论文未验证真机、VLA 控制或标准后训练基准。

## 对 wiki 的映射

- [Nestor 论文详情](../../wiki/entities/paper-nestor-nested-sparsity.md)
