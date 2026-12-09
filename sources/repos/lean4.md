# leanprover/lean4 官方源码

- **类型：** repo
- **链接：** <https://github.com/leanprover/lean4>
- **许可证：** Apache-2.0
- **项目页：** [Lean 官方资料](../sites/lean4.md)
- **论文：** [Lean 4 系统论文](../papers/lean4_cade_2021.md)
- **核对版本：** [v4.36.0 · 611c117](https://github.com/leanprover/lean4/tree/611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9)
- **核对范围：** CLI 批处理路径、普通定理声明及 kernel 检查；未构建仓库。
- **通读：** 已完成
- **对应节点：** [Lean 4](../../wiki/entities/lean4.md)

| 环节 | 已核对入口 |
| --- | --- |
| C++ 入口到 shell | [src/shell/lean.cpp](https://github.com/leanprover/lean4/blob/v4.36.0/src/shell/lean.cpp) 调 `lean_main`；[src/util/shell.cpp](https://github.com/leanprover/lean4/blob/v4.36.0/src/util/shell.cpp) 桥接 `lean_shell_main`。 |
| 读取与前端 | [Lean/Shell.lean](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Shell.lean) 读取输入、调用 [Elab.runFrontend](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Elab/Frontend.lean#L269)。 |
| 解析与细化 | [Language/Lean.lean](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Language/Lean.lean) 的 `process` 处理快照、调用 `Parser.parseCommand` 与 `Elab.Command.elabCommandTopLevel`。 |
| 声明入环境 | [Elab/Declaration.lean](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Elab/Declaration.lean#L161) 的 `elabDeclaration` 将定义类声明交给 `elabMutualDef`；[Elab/PreDefinition/Basic.lean](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Elab/PreDefinition/Basic.lean#L190) 构造 `Declaration.thmDecl` 并调用 `addDecl`。 |
| 内核检查 | [Lean/AddDecl.lean](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/AddDecl.lean) 调 [Environment.addDeclCore](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Environment.lean#L841)，默认检查经 `lean_add_decl` 进入 [src/kernel/environment.cpp](https://github.com/leanprover/lean4/blob/v4.36.0/src/kernel/environment.cpp#L286)。 |
