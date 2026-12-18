---
type: entity
status: complete
project_id: zword
repository_owner: sai2fast
updated: 2026-12-18
tags: [repo, software]
code: https://github.com/sai2fast/zword
summary: "用 Rust 实现的静态反编译器，把机器码翻成 C 伪代码，并区分原始证据与推断。"
original:
  - ../../sources/repos/zword.md
sources:
  - ../../sources/repos/zword.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-planning-feedback.md
---

# Zword：可追溯的二进制反编译 | Evidence-Linked Binary Decompilation

## 一句话定义

Zword 将编译产物转成近似 C 的表示，保留输出到原始指令的线索。面向获授权的二进制审阅，尤其强调把读到的字节和推出来的类型、控制流分开。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
| --- | --- | --- |
| GED | Graph Edit Distance | DecBench 用于对比控制流结构的指标 |
| DWARF | DWARF Debugging Information Format | 用来核对类型的调试信息格式 |

## 为什么重要

代码看起来通顺不代表它与原始程序等价。可回溯的证据让读者能区分文件事实、推断结果和未完成部分。

## 核心机制

```mermaid
flowchart LR
    A["获授权的编译产物"] --> B["解码机器指令"]
    B --> C["推断控制流与类型"]
    C --> D["生成带证据标注的伪代码"]
    D --> E["人工核对证据与不确定项"]
```

## 工程实践

[官方 v0.2.3 的 DecBench 表](https://github.com/sai2fast/zword/blob/v0.2.3/benchmarks/results/decbench-0.2.3/README.md)里，纯 C 输出的 Union 得分分别为样本集 38.0%、未优化 58.8%、优化 40.7%。Union 表示控制流、类型或重编译字节三项中至少一项完全吻合；并非三项同时满足，也不是原始源码恢复率。

## 局限

这些是维护者运行评分器得到的结果，不是官方榜单条目或本次复现。伪代码不能还原原作者的注释或命名；汇编、推断类型和完整性标记应分开解读。

## 关联

对照 [代码智能体验证](../methods/coding-agent-verification-loops.md)中「提出结果」与「独立核验」的区别。语言生态见 [Rust](./rust-language.md)。

- [智能体规划与反馈](../methods/agent-planning-feedback.md)：静态审阅得到的线索可作为回查反馈，不应替代独立核验。

## 参考来源

- [官方资料归档](../../sources/repos/zword.md)

## 继续阅读

先读作者的评测定义，再看分指标表；不要把覆盖率和正确率合成一个数字。
