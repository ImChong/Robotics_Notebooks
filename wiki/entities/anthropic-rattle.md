---
type: entity
project_id: anthropic-rattle
code: https://github.com/anthropics/rattle
tags: [formal-verification, programming-language, rust, compilers, software-engineering]
status: complete
updated: 2026-12-19
original:
  - ../../sources/repos/anthropic-rattle.md
sources:
  - ../../sources/repos/anthropic-rattle.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-skill-packaging.md
  - ./rust-language.md
summary: "Anthropic Rattle 是类 Rust 系统语言研究预览：用 AnTT 检查中间表示的契约证明，再用已验证后端把对应保证传递到模型中的 x86-64 Linux 可执行文件。"
---

# Anthropic Rattle / 契约驱动的可验证系统编程工具链

## 一句话定义

Rattle 把「程序应做什么」写成前置和后置条件，再用 AnTT 检查证明。后端定理在指定假设下把中间表示的性质传到机器模型中的可执行文件；这并不等于编译器、操作系统和实体硬件全都经过证明。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MIR | Mid-level Intermediate Representation | 契约与程序逻辑实际验证的编译器中间表示 |
| FFI | Foreign Function Interface | 调用外部语言代码的接口；声明的契约作为假设 |
| I/O | Input/Output | 读写等外部交互；证明描述的是模型内的调用与结果，不是物理效果 |

## 为什么重要

对控制器附近的纯软件模块，「没遇到崩溃」和「在给定输入条件下能满足声明的性质」不是一回事。Rattle 适合作为理解契约与可信边界的案例，而不是直接替换实时控制栈；例如缓冲或数据转换的边界性质可用契约表达，但不能从中推出电机时序或整机安全。

## 核心原理

- **Rattle** 是类 Rust 的系统语言。每个已验证调用者证明 `requires`，函数返回时满足 `ensures`；这些谓词不作为运行时检查执行。自动推导和人工证明可混用，`unsafe` 不会自动免除验证义务。
- **AnTT** 为规范、逻辑和证明提供类型理论及检查器。借用分析、战术和证明生成器可生成证据，但 AnTT 检查结果；证明通过不代表契约写对了。
- **形式机器模型** 提供 x86-64 指令和 Linux 用户进程语义。后端定理针对不会在 MIR 中出错、且没有外部代码的已验证构建；公平执行、环境和资源假设不会自动在真机检查。源码到 MIR 的前端正确性仍是可信假设。

```mermaid
flowchart LR
    S["Rattle 源码与契约"] --> F["受信任的前端"]
    F --> M["具备形式语义的 MIR"]
    M --> O["生成证明义务"]
    O --> A["AnTT 检查证明"]
    M --> B["具备语义保留定理的后端"]
    A --> B
    B --> E["x86-64 Linux 可执行文件"]
    E --> X["在带假设的机器模型中解释保证"]
```

## 工程实践

- 官方自举流程先由 Cargo 构建 AnTT，再由 AnTT 运行引导编译器，最终两次优化构建要逐字节一致。自举一致性是构建检查，不是实际 `rattle` 工具二进制本身已经验证。
- 官方表达式编译器示例证明生成文件在给定模型和输出可用等假设下打印解释器结果；命令行解析和落盘不在同一个功能契约内。
- 仓库有 Rattle 和 AnTT 的 Agent Skill 指引，但证明是否有效取决于检查器、契约与可信基础，不取决于是否通过 Agent 生成。本文没有自举或运行上游样例。

### 源码运行时序：标准输入复制示例

官方 `cat` Bazel 目标使用 `tests/programs/cat/src/main.rt`。以下整理的是已核对的程序调用顺序，不是推断的编译器时序。

```mermaid
sequenceDiagram
    participant M as main
    participant C as copy
    participant L as std::io
    M->>C: 调用 copy
    Note over C: 分配 4096 字节缓冲区
    loop 读取至 EOF 或 I/O 错误
        C->>L: read(0, buffer)
        L-->>C: 返回长度或错误
        alt 读到数据
            loop write_all 处理短写
                C->>L: write(1, 剩余字节)
                L-->>C: 返回已写长度或错误
            end
        else EOF 或错误
            C-->>M: 返回复制结果
        end
    end
    Note over M: 对应退出码 0 或 1
```

## 局限与风险

- 上游标注研究预览，不建议生产使用或用于验证不可信代码。前端、AnTT、构建链和模型假设仍在可信基础中，且上游明确记载已知问题。
- 后端定理没有实时延迟、内存占用或物理安全保证。资源耗尽仍可中止；存在 FFI 时，外部契约作为假设，证明范围止于 MIR；跳过证明的构建不享有验证保证。
- 当前目标为 x86-64 Linux，不能据此声称支持机器人常见的 ARM 控制器。README 的加速目标不等于经此入库验证的性能测试结果。

## 关联页面

- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：形式证明和测试各有验收范围，交付时应把假设和证据分开。
- [Agent Skill 封装](../methods/agent-skill-packaging.md)：技能指引辅助工具使用，但不提供程序正确性证据。
- [Rust](./rust-language.md)：区分类 Rust 语法、所有权规则与对具体功能契约的额外证明。

## 参考来源

- [官方资料核对与固定版本](../../sources/repos/anthropic-rattle.md)
- [已验证后端的定理、前提与边界](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/backend/refinement/README.md)

## 推荐继续阅读

- [官方语言指南](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md)：从函数契约到循环不变式。
- [官方威胁模型](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md)：查清可信基础与部署限制。
