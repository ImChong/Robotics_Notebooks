---
type: entity
project_id: lean4-language
project: https://lean-lang.org/
code: https://github.com/leanprover/lean4
code_scope: "Lean 4 当前语言编译器的默认 CLI 路径，核对 v4.36.0。"
project_distinction: "工具实体面向当前发行版和完整 CLI；独立 CADE-28 论文页的源码范围仅为历史伴随样例 doc/BoolExpr.lean。"
institutions: [lean-fro]
tags: [formal-verification, programming-language, tooling, theorem-proving]
status: complete
updated: 2026-12-09
summary: "Lean 4 是依赖类型语言和交互式定理证明器；前端与 tactic 构造候选证明项，小型内核检查声明。"
original:
  - ../../sources/papers/lean4_cade_2021.md
sources:
  - ../../sources/sites/lean4.md
  - ../../sources/repos/lean4.md
  - ../../sources/papers/lean4_cade_2021.md
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/coding-agent-verification-loops.md
  - ./paper-leap-lean-as-policy.md
  - ./paper-lean4-system-description.md
---

# Lean 4：函数式语言与交互式定理证明器 / Lean 4 Programming Language and Theorem Prover

## 一句话定义

Lean 4 把命题表示为类型，把证明表示为该类型的项：人或 AI 可以生成证明，由 Lean 内核检查该项是否符合声明的类型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| ITP | Interactive Theorem Prover | 交互地构造和检查证明 |
| FRO | Focused Research Organization | 维护 Lean 项目的非营利组织 |
| LSP | Language Server Protocol | 为编辑器提供增量诊断、补全和证明状态 |
| DSL | Domain-Specific Language | 针对特定领域扩展语法与检查 |

## 为什么重要

[智能体规划与反馈执行](../methods/agent-planning-feedback.md)可以让模型提出动作与约束，由独立组件核验候选。在 [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md) 中，Lean 适合为定义清楚的离散不变量补充形式证据，端到端测试仍负责检查系统的实际行为。

## 核心原理

命题写成 `Prop`；证明既可直接写项，也可用 `by` 运行 tactic 构造。卫生宏负责表面语法，elaborator 插入隐式参数和类型类实例，内核核验核心声明。在证明以外，Lean 可写严格求值的函数与 `IO` 程序。mathlib 是社区库，不等同于内核。

```mermaid
flowchart LR
  A["规格、定义与假设"] --> E["解析、宏与 Elaboration"]
  B["手写证明项或 tactic 构造"] --> E
  E --> K["内核核验声明"]
  K -->|通过| V["供后续证明复用"]
  K -->|失败| D["诊断并修订"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户
  participant S as lean_main / shellMain
  participant F as Elab.runFrontend
  participant P as Language.Lean.process
  participant E as elabDeclaration / addDecl
  participant K as Lean kernel
  U->>S: lean Contract.lean
  S->>F: 读取文件并传入内容和选项
  F->>P: 处理导入和命令快照
  P->>P: Parser.parseCommand
  P->>E: elabCommandTopLevel 分派定理声明
  E->>K: 用 addDecl 提交类型和证明项
  K-->>E: 已检查环境或异常
  E-->>P: 记录命令结果与诊断
  P-->>F: 汇总快照
  F-->>S: 返回环境或失败
  S-->>U: 诊断和退出状态
```

据 [v4.36.0 源码](../../sources/repos/lean4.md)走读，未运行编译器或机器人。

## 工程实践

在官方 Playground 或固定版本 CLI 中从一个不依赖 mathlib 的谓词开始。下面只论证索引合法性；把证明目标里的索引 `0` 换成 `n + 1` 后，原证明项不应再通过检查。

```lean
def admissible (jointCount joint : Nat) : Prop := joint < jointCount

theorem firstJointAdmissible (n : Nat) : admissible (n + 1) 0 :=
  Nat.zero_lt_succ n

#print axioms firstJointAdmissible
```

审查 `#print axioms` 的依赖，识别 `sorry` 引入的 `sorryAx`，确认使用的其他假设值得信任。

## 局限与风险

- 内核核验的是形式化命题；漏写碰撞体、单位错误、虚假输入等不由 Lean 自动发觉。
- [LEAP](./paper-leap-lean-as-policy.md)区分符号规格、数值求解与执行前检查。动作通过规范不等于实机绝对安全。
- [AlphaProof Code](https://deepmind.google/blog/introducing-alphaproof-code/)以 Lean 核验生成的证明；自然语言题目的形式化是否忠实则是另一层判断。

## 关联页面

- [CADE-28 系统论文](./paper-lean4-system-description.md)
- [LEAP：用 Lean 定义和核验机器人动作](./paper-leap-lean-as-policy.md)
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [Lean 官方站点和文档](../../sources/sites/lean4.md)
- [Lean 官方仓库与源码入口](../../sources/repos/lean4.md)
- [CADE-28 作者全文](../../sources/papers/lean4_cade_2021.md)

## 推荐继续阅读

- [官方定理证明教程](https://lean-lang.org/theorem_proving_in_lean4/) · [官方函数式编程教程](https://lean-lang.org/functional_programming_in_lean/) · [语言参考](https://lean-lang.org/doc/reference/latest/) · [mathlib API](https://leanprover-community.github.io/mathlib4_docs/)。
