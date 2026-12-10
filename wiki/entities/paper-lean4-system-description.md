---
type: entity
project_id: lean4-cade-2021-system-description
doi: "10.1007/978-3-030-79876-5_37"
code: https://github.com/leanprover/lean4/blob/cade2021/doc/BoolExpr.lean
code_scope: "CADE-28 历史伴随代码 doc/BoolExpr.lean。"
project_distinction: "独立 DOI 的 2021 系统论文；现行工具文档及 CLI 源码由 Lean 4 工具实体承载。"
tags: [paper, microsoft, kit, formal-verification, programming-language, theorem-proving]
status: complete
updated: 2026-12-10
summary: "CADE-28 论文介绍 Lean 4 自举、卫生宏、表化类型类搜索、可信内核、C 代码生成与增量编辑器。"
original:
  - ../../sources/papers/lean4_cade_2021.md
sources:
  - ../../sources/papers/lean4_cade_2021.md
related:
  - ./lean4.md
  - ../methods/agent-planning-feedback.md
  - ../methods/coding-agent-verification-loops.md
---

# Lean 4 定理证明器与编程语言（系统描述） / The Lean 4 Theorem Prover and Programming Language (System Description)

## 一句话定义

Leonardo de Moura 与 Sebastian Ullrich 在 CADE-28 说明如何用 Lean 自身重写 Lean，并同时实现可扩展的交互式证明器和严格求值的函数式语言。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| CIC | Calculus of Inductive Constructions | Lean 项目早期使用的逻辑基础 |
| ITP | Interactive Theorem Prover | 交互式定理证明器 |
| FBIP | Functional But In-Place | 独占时原地更新，保持纯函数语义 |
| IR | Intermediate Representation | 擦除证明后用于编译的中间表示 |
| LSP | Language Server Protocol | 提供交互编辑和证明状态 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 作者 | Leonardo de Moura、Sebastian Ullrich |
| 机构 | 微软研究院（Microsoft Research）、卡尔斯鲁厄理工学院（KIT） |
| 出版 | CADE-28，2021，LNCS 12699，625–635 页 |
| 原文 | [作者 PDF](https://lean-lang.org/papers/lean4.pdf) · [出版方 DOI](https://doi.org/10.1007/978-3-030-79876-5_37) |

## 为什么重要

论文将[验证闭环](../methods/coding-agent-verification-loops.md)中的证据生成和证据检查分开：宏与 tactic 可由用户编写，证明核验保留在内核。[机器人规划与反馈执行](../methods/agent-planning-feedback.md)可借鉴职责分离，但原论文没有测机器人规划。

## 核心原理与方法

- §1：用 Lean 重写自身，暴露工具内部接口，并支持将证明自动化编译成原生插件。
- §2：卫生宏避免意外名称捕获；elaborator 解类型约束，表化搜索复用类型类查询；tactic 构造证明项。
- §3：编译擦除证明，表达式转为 IR 后生成 C；引用计数确定值能否就地复用。
- §§4–5：增量 LSP 返回中间证明状态与诊断，小型内核负责声明检查，也允许将开发产物导出给独立检查器。

```mermaid
flowchart LR
  A["Lean 源码"] --> E["卫生宏和 Elaboration"]
  T["可扩展 tactic 和类型类"] --> E
  E --> K["内核检查声明"]
  K --> P["可复用定义和定理"]
  P --> R["从运行时代码擦除证明并生成 IR"]
  R --> C["生成 C"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant E as 样例的声明细化
  participant I as induction tactic
  participant S as simp tactic
  participant K as 类型检查内核
  E->>I: 证明 denote_simplify_eq
  I-->>E: 按 BoolExpr 构造子分解目标
  E->>S: 向递归分支加入归纳假设
  S-->>E: 按 simp 引理改写 simplify 和 denote 等式
  E->>K: 提交证明项与命题类型供检查
```

依据 [cade2021 的 BoolExpr.lean](https://github.com/leanprover/lean4/blob/cade2021/doc/BoolExpr.lean)；这是交互证明构造过程，不是编译后布尔程序的动态调用。

## 工程实践

先定义布尔表达式、化简器和求值器，再做归纳证明。区分缺少构造子的重写定理与漏传归纳假设这两类失败；现行 CLI 见 [Lean 4](./lean4.md)。

## 实验与评测

§2 的例子证明在任意给定变量上下文中，`simplify` 保持 `denote`，而不是在有限样例上统计通过率。§3 的列表映射展示独占对象的内存复用；论文没有能据此推断现代版本延迟的完整性能表。

## 对比

| 架构维度 | Lean 4（自举 + 可扩展前端） | 传统 ITP / 分离式编译路线对照 | 论文依据 |
|---|---|---|---|
| **元编程与内核边界** | 卫生宏与 tactic 可由用户扩展并编译为原生插件，声明核验严格收敛至小型可信内核（支持导出独立检查） | 自动化脚本与核心语言割裂，或前端直接参与可信基扩展 | §§1–2, §5 |
| **证明与执行一体化** | 擦除证明转 IR 生成 C，结合 FBIP 引用计数实现独占对象原地复用 | 证明器与严格求值通用语言分离，或缺乏纯函数语义下的原地更新 | §3 |
| **交互反馈** | 增量 LSP 返回中间证明状态与诊断 | 批处理式整文件重检，交互粒度较粗 | §§4–5 |

## 结论

Lean 4 的设计把证明生成放在可扩展前端，把声明核验放进小型内核，并支持把函数式程序编译运行。

- 分别测 tactic 找到证明的成本与内核复核的成本。
- 核对形式化命题涵盖的输入范围，再检查公理依赖和建模假设。
- 原地复用受对象共享限制，不能推导实时上限。
- 用论文补架构动机，用固定版本源码复现实装路径。

## 局限与风险

2021 年论文不是现行规范；布尔化简的保真结论以声明的求值语义为边界，不能自动推广到外部系统。

## 关联页面

- [Lean 4 语言与工具](./lean4.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)

## 参考来源

- [作者全文、出版信息及伴随源码](../../sources/papers/lean4_cade_2021.md)

## 推荐继续阅读

- [Lean 官方文档与引用格式](https://lean-lang.org/learn/)
