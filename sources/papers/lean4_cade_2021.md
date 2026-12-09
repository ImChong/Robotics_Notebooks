# The Lean 4 Theorem Prover and Programming Language (System Description)

- **类型：** paper
- **作者：** Leonardo de Moura、Sebastian Ullrich
- **机构：** 微软研究院（Microsoft Research）；卡尔斯鲁厄理工学院（KIT）
- **发表：** CADE-28，2021，LNCS 12699，625–635 页
- **DOI：** [10.1007/978-3-030-79876-5_37](https://doi.org/10.1007/978-3-030-79876-5_37)
- **链接：** [作者全文 PDF](https://lean-lang.org/papers/lean4.pdf) · [出版方 HTML](https://link.springer.com/chapter/10.1007/978-3-030-79876-5_37)
- **代码：** [论文配套 BoolExpr.lean](https://github.com/leanprover/lean4/blob/cade2021/doc/BoolExpr.lean)
- **核对范围：** 作者全文 11 页（§§1–5、致谢和参考文献），并检查伴随的 BoolExpr 源码；不把 2021 系统设计视为当前版本逐项说明。
- **通读：** 已完成
- **对应节点：** [论文详情](../../wiki/entities/paper-lean4-system-description.md)
- **相关来源：** [官方文档](../sites/lean4.md) · [当前源码](../repos/lean4.md)

## 证据索引

- §1：用 Lean 自身重写 Lean，插件可调用内部接口并编译。
- §2：从布尔函数和定义等价进入结构归纳与语义保真；宏、tactic 与类型类搜索职责不同。
- §3：严格求值；先擦除证明、转换到 IR 再生成 C；引用计数判断共享，从而有条件地复用存储。
- §§4–5：增量 LSP 与小型可信内核；性能讨论不构成机器人运行基准。
