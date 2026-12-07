# KellerJordan/Muon

> 来源归档

- **标题：** Muon
- **类型：** repo
- **来源：** Keller Jordan 等
- **链接：** https://github.com/KellerJordan/Muon
- **关联博客：** [sources/blogs/muon_keller_jordan_2024.md](../blogs/muon_keller_jordan_2024.md)
- **入库日期：** 2026-07-14
- **一句话说明：** Muon 优化器的官方 PyTorch 实现与引用入口；Citation 指向 Keller Jordan 博客而非 arXiv。
- **核对范围：** 已通读官方仓库 `KellerJordan/Muon@f98f1ca` 的 `README.md`（78 行）、`setup.py`（27 行）与 `muon.py`（286 行全文件）。
- **通读：** 已完成

## 为什么值得保留

- 社区默认实现来源；NanoGPT / Modded-NanoGPT speedrun 广泛采用。
- README Citation 明确引用博客 post，印证 Muon 的**首发形态是博客 + 代码**。

## 核心源码模块（`KellerJordan/Muon@f98f1ca`）

- `zeropower_via_newtonschulz5(G, steps=5)`：将输入张量转为 `bfloat16`，若行数大于列数则转置以在较小维做 `A = X @ X.mT`，按 Frobenius 范数归一化（`+ 1e-7`）后执行 5 步五次迭代（系数 `3.4445, -4.7750, 2.0315`）。实现注释指出其输出近似 $US'V^\top$（$S'_{ii}\sim \mathrm{Uniform}(0.5, 1.5)$），经验上与精确 $UV^\top$ 效果无损。
- `muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True)`：先 `momentum.lerp_(grad, 1 - beta)` 并可选 Nesterov 外推；4D 卷积核展平为 `(out_channels, -1)`；正交化后乘以宽高比缩放 `max(1, update.size(-2) / update.size(-1))**0.5`。
- 四个优化器类：`Muon`（`dist.all_gather` 分片并行）、`SingleDeviceMuon`（单卡）、`MuonWithAuxAdam`（通过 `use_muon` 布尔标志在同一优化器内混跑分布式 Muon 与 `adam_update`）、`SingleDeviceMuonWithAuxAdam`（单卡混跑）。
- 默认超参：Muon 组 `lr=0.02`、`momentum=0.95`、`weight_decay=0`；辅助 AdamW 组 `lr=3e-4`、`betas=(0.9, 0.95)`、`eps=1e-10`。

## 对 wiki 的映射

- [Muon（方法页）](../../wiki/methods/muon.md)
- [karpathy/autoresearch](../../wiki/entities/karpathy-autoresearch.md)
