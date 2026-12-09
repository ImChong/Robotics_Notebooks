---
type: entity
project_id: formalgen-mit
tags: [paper, mit, formal-verification, lean, finite-element, agentic-design]
status: complete
updated: 2026-12-10
arxiv: "2611.41809"
venue: "arXiv"
code: https://github.com/lamm-mit/FormalGen
summary: "FormalGen 将物理定律、适用域和证据表达成可组合映射，以 Lean 审核命题，再用有限元检验数值预测。"
original:
  - ../../sources/papers/formalgen_arxiv_2611_41809.md
  - ../../sources/repos/formalgen-mit.md
sources:
  - ../../sources/papers/formalgen_arxiv_2611_41809.md
  - ../../sources/repos/formalgen-mit.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/engineering-simulation-workflow.md
  - ../../roadmap/depth-agentic-robotics.md
---

# FormalGen: Agentic formalization and verification of physical mechanisms for compositional design / 物理机制的智能体形式化与组合设计验证

## 一句话定义

FormalGen 将论文里的物理规律编成带适用域的映射，再由智能体提出可组合的新机制，用 Lean 检查命题，最后用数值求解器检验物理预测。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FEM | Finite Element Method | 独立数值检验，不是形式证明 |
| UQ | Uncertainty Quantification | 后续做参数与模型不确定性评估 |
| SI | International System of Units | 接口维度检查的单位体系 |
| LLM | Large Language Model | 提议、审阅与修复证明，不代替证明内核 |

## 为什么重要

两个部件即使单位一样，也不一定输出同一物理量，或者能同时满足约束。把输入、输出、适用域和来源绑定后，一条局部证明才能成为新的设计组件。它是设计时的核验案例，不是机器人执行策略。

| 字段 | 核对结果 |
|---|---|
| 机构 | 麻省理工学院（MIT） |
| 作者 | Lee Marom、Markus J. Buehler |
| 文献 | arXiv:2611.41809v1，2026-11-30 |

## 核心原理

- **重建与组合。** 控制变量、单位、约束和来源录成结构化接口。若每个映射保证输入域映入输出域，局部证明可逐层传递至组合；参考公式与声称等价的平行路径也要检查。
- **评审与形式证明。** 来源审核与 Lean 检查都要通过。修复证明可换 proof term、添加已证明引理，不能改既有定义、假设和命题；修改模型要重新验证。
- **变异与测试。** 添加、替代或跨模型移植定律，记录保留和改写。数值失败可回到物理假设重建；一次 Lean 通过并不证明输入模型正确，也不证明达到设计目标。

```mermaid
flowchart LR
  papers["论文与目标响应"] --> model["重建物理定律与参考模型"]
  model --> compose["组合或变异：类型与适用域"]
  compose --> verify["来源审阅 + Lean 检查"]
  verify -->|通过| test["独立数值测试"]
  test -->|不一致| model
  test -->|记录通过范围| registry["证据与证明存档"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as scripts/run_example.py
  participant L as library
  participant V as verification
  participant K as Lean
  participant T as testing.workflow
  R->>L: read_case 校验归档文件哈希
  R->>L: verify_case 加载已存证明
  L->>V: verify 生成当前 static_maps 义务
  V->>K: 编译证明并审计公理依赖
  K-->>V: 证明检查结果
  V-->>L: verification 记录
  L-->>R: 确认模型与证书配对
  R->>R: 对照数值参考并写 composition 和 discovery
  R->>T: 运行已保存案例的测试流程
  T-->>R: 区分在线计算与归档回归结果
```

## 工程实践

- 从公开案例固定哈希、域假设和参考公式。对照 [代理验证闭环](../methods/coding-agent-verification-loops.md) 与 [工程仿真流程](../methods/engineering-simulation-workflow.md) 分别记录证明、数值和实物证据。
- 离线案例与调用模型 API 生成新候选是不同路径。先核对 `lean/lean-toolchain` 与求解器版本；新生成测试脚本先隔离复核，不能以普通账户权限运行未知代码。

## 评测与对比

| 项目 | 作者报告与边界 |
|---|---|
| 组合搜索 | 32 个机制中恢复 100 条已验证可行连接：组合图平均排到 455，纯连通性 15,166，候选约少 97%；220 条有可行状态，其中 203 条由 Lean 核验、17 条由区间算术核验。 |
| 证明复用 | 注册表从 8 到 32 个机制时，单律证明中位数 58→234，两机制链 175→4,766；证明的是域保持，不是新增实验证据。 |
| 光驱竹–向日葵式结构 | 按设定的 53° 与 0° 纤维取向，预测抗弯刚度比 2.460，FEM 为 2.447；24 个采样方案的刚度误差在 1.8% 内。另做的黏结条有限应变仿真未达到零度且超材料强度限制。 |

## 局限与风险

- 材料例为数值试验，未做物理装置实验；规定纤维取向不等于实际能由光驱达到该取向。
- 域存在证明只需存在合规状态，不能外推到任意参数。文献未找到等价构造只相对于论文使用的检索语料成立。

## 结论

FormalGen 的主要价值是把每条物理假设、证明和数值观测分开保存，使组件可复用且失败可归因。

- 域匹配和量纲对齐是不同检查。
- 把来源真实性、Lean 定理和 FEM 数值误差分层验收。
- 优先实验验证最薄弱的耦合假设，而不是只复测推导末端数值。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)
- [Agentic Robotics 纵深 Stage 3](../../roadmap/depth-agentic-robotics.md)：作为设计期形式核验的对照，不是在线安全护栏。

## 参考来源

- [论文正文与附录](../../sources/papers/formalgen_arxiv_2611_41809.md)
- [官方代码与运行入口](../../sources/repos/formalgen-mit.md)

## 推荐继续阅读

- [固定源码中的验证说明](https://github.com/lamm-mit/FormalGen/blob/84c9d2a565a9c4be022d13d3ca33522b044030e4/docs/verification.md)
- [Lean 语言与证明入门](https://lean-lang.org/theorem_proving_in_lean4/)
