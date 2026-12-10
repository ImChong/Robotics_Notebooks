# RoboDrop（arXiv:2609.10021）

- **核对范围：** 受付费墙、登录/验证码拦截、访问失效或缺乏开放全文限制，暂未获取可核验的一手全文；仅保留既有元信息与公开摘要线索。
- **通读：** 未完成

> 来源归档（ingest）

- **标题：** RoboDrop：基于局部梯度兼容性的 VLA 后训练数据筛选
- **英文标题：** RoboDrop: Curating VLA Post-Training Data via Local Gradient Compatibility
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.10021>
- **PDF：** <https://arxiv.org/pdf/2609.10021>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_manipulation_2026-09-14.md](../blogs/wechat_shenlan_weekly_manipulation_2026-09-14.md)

## 核心论文摘录

### 1) 局部梯度兼容性筛选

- 剔除与当前策略梯度冲突样本。
- **对 wiki 的映射：** [../../wiki/entities/paper-robodrop-vla-post-training.md](../../wiki/entities/paper-robodrop-vla-post-training.md)

### 2) 对比语义/视觉验证集

- 传统 val 不能预测微调收益。
- **对 wiki 的映射：** [../../wiki/entities/paper-robodrop-vla-post-training.md](../../wiki/entities/paper-robodrop-vla-post-training.md)

### 3) 真机 SR 35%→67.5%

- 数据质量>数量。
- **对 wiki 的映射：** [../../wiki/entities/paper-robodrop-vla-post-training.md](../../wiki/entities/paper-robodrop-vla-post-training.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页
