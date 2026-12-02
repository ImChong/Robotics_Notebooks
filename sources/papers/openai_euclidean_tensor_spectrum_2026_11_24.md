# Euclidean geometry in the asymptotic spectrum of tensors

- **类型：**研究预印本
- **作者与机构：**OpenAI（原文署名）
- **版本：**2026-11-24 版，固定提交 `3344da59991ed94f9ba711217b29c1d760badfa6`
- **论文：**[GitHub 官方 PDF](https://github.com/openai/math/blob/3344da59991ed94f9ba711217b29c1d760badfa6/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf)
- **项目资料：**[论文目录及 LaTeX](https://github.com/openai/math/tree/3344da59991ed94f9ba711217b29c1d760badfa6/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026) · [Lean 家族 379 形式化目录](https://github.com/openai/math/blob/3344da59991ed94f9ba711217b29c1d760badfa6/lean/docs/379.md)
- **核对范围：**官方 86 页 PDF 的定理、证明组织和三部分共 16 节；详核定理 1.1、1.2、5.3、6.1、图 1–2、末节反证及官方 Lean 范围。未独立重做所有证明或编译 Lean。
- **通读：** 已完成

## 核心摘录与映射

1. **§1–6：**谱点在局部限制下单调、对直和可加、对张量积可乘。实 Hilbert 空间中有限站点共享一个标签的价格，等于归一化平均宽度乘以标签的信息量。见[核心原理](../../wiki/entities/paper-euclidean-tensor-spectrum.md#核心原理)。
2. **§7–16：**假定谱平坦维数存在上界，从排除更高维立方体出发，两条论证分别构造网络压缩和带标签置换的受控近似，汇合于摊还模拟与外部导线上的反证。见[证明流程](../../wiki/entities/paper-euclidean-tensor-spectrum.md#证明流程)。
3. **公开范围：**LaTeX/BibTeX 与选定定理的 Lean 工件公开；官方目录将无限维实 Hilbert 空间扩展列为未形式化，不是 GPU 或机器人应用实现。见[局限与风险](../../wiki/entities/paper-euclidean-tensor-spectrum.md#局限与风险)。
