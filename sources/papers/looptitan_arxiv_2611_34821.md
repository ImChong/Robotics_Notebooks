# LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

- **类型：** paper（Phase 1 技术报告）
- **作者：** Zichen Tian、Yudong Lu、Xuansheng Wu、Na Zou、Xia Hu、Guanchu Wang、Qianru Sun
- **机构：** 上海人工智能实验室（Shanghai Artificial Intelligence Laboratory）、新加坡管理大学（Singapore Management University）
- **版本：** arXiv:2611.34821v1，2026-11-25 提交
- **原文：** [版本记录](https://arxiv.org/abs/2611.34821v1) · [PDF](https://arxiv.org/pdf/2611.34821v1) · [HTML](https://arxiv.org/html/2611.34821v1)
- **官方资料：** [项目主页](https://datamllab.github.io/LoopTitan/) · [MIT 源码](https://github.com/datamllab/LoopTitan/tree/207000e38c190b6ea9f354aa2ba350048c8aea06) · [NaturalScale 模型合集](https://huggingface.co/collections/NaturalScale/looptitan-phase-1)
- **核对范围：** 公开 PDF 全 45 页，正文 §1–10 与附录 A–E（预算和训练口径、消融、等价证明与假设、推理深度分析及发布清单），与 HTML 和官方项目说明交叉核对；核读固定版本的预算入口、模型前向、缓存与本地生成代码。Hugging Face 合集 API 返回 17 个非 gated 模型条目和 1 个论文条目；未下载权重或逐一运行。
- **通读：** 已完成

## 核心证据

1. **预算匹配后隔离参数复用（§2–3、表 1）。** 使用计算深度相同但中段层参数独立的对照，把参数复用与更深更窄的几何形状、专家布局和残差缩放分开。1.3B / 5B token 主实验中，在 AdamW 和 Muon 下最后的共享步骤分别使损失均值上升 0.7、0.6 mBPB，均落在双标准误范围内。→ 对 wiki 的映射：[LoopTitan](../../wiki/entities/paper-looptitan.md)、[通用循环模型](../../wiki/concepts/general-looped-models.md)。
2. **残差缩放影响优化器有效步长（§4、附录 C）。** 等价推导以输出投影为对象，涉及初始化和学习率重参数化、权重衰减系数调整，并依赖论文列明的归一化与精度条件，不能当作任意模型的全局学习率替换。→ 对 wiki 的映射：[Muon](../../wiki/methods/muon.md)。
3. **固定参数增加计算是另一组对照（§5、图 4、附录 B.7）。** Muon 下额外一次访问改善 11.5 mBPB，等参数等计算的独立深层对照改善 10.4 mBPB，即收益的 90.2%；这不是准确率、吞吐量或端到端延迟。→ 对 wiki 的映射：[LoopTitan 评测](../../wiki/entities/paper-looptitan.md#实验与评测)。
