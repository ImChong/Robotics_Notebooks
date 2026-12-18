---
type: entity
status: complete
project_id: rust-language
repository_owner: rust-lang
updated: 2026-12-18
tags: [repo, software]
code: https://github.com/rust-lang/rust
summary: "Rust 用所有权和借用约束管理资源；官方 Book、Reference 与 Cargo 分别解释用法、语言规则与构建。"
original:
  - ../../sources/repos/rust-language.md
sources:
  - ../../sources/repos/rust-language.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/agent-tool-use-interface.md
---

# Rust 编程语言：所有权与工程工具链 | Rust Language and Toolchain

## 一句话定义

Rust 是一门用编译器检查所有权和借用关系的系统编程语言。Book 适合学习，Reference 用来查规则，Cargo Book 用来查构建和依赖管理。三份文档不是同一用途。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
| --- | --- | --- |
| RAII | Resource Acquisition Is Initialization | 将释放资源与对象生命周期绑定 |
| FFI | Foreign Function Interface | Rust 与 C 等语言互调的接口边界 |
| MSRV | Minimum Supported Rust Version | 项目承诺支持的最低编译器版本 |

## 为什么重要

例如解析机器人日志时，采集端持有一帧的字节缓冲。解析函数只读 `&[u8]` 就不必接管或复制整帧；若消费者要独立持有这帧，可显式转移所有权。这能让缓冲的持有方和释放时机更容易核对。

## 核心机制

```mermaid
flowchart LR
    A["拥有传感帧缓冲"] -->|"只读访问"| B["共享借用"]
    A -->|"原地修改"| C["独占可变借用"]
    A -->|"交由下游持有"| D["转移所有权"]
    B --> E["编译时核对借用是否有效"]
    C --> E
    D --> F["新所有者管理资源生命周期"]
```

普通非 `Copy` 值在转移后不能再从旧绑定取用。对同一数据，有效的共享借用不能与独占可变借用重叠；引用不能活得比它指向的数据还久。

## 工程实践

从 [The Rust Programming Language 第 4 章](https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html)的所有权、借用示例开始，再用 [Cargo Book](https://doc.rust-lang.org/cargo/)搭一个日志格式转换器。先对解析器编写正常帧、空帧、长度不符的测试，再将 I/O 和解析拆开。语言细节查 [Reference](https://doc.rust-lang.org/reference/)，迁移 edition 查 [Edition Guide](https://doc.rust-lang.org/edition-guide/)。Edition 与 rustc 版本是不同的概念。

## 局限

内存安全不等于实时、没有死锁或通信协议正确。控制链路仍需在目标硬件测延迟分布，并审阅跨语言内存与线程约定。本条不宣称验证任何 ROS 2 驱动或硬件。

## 关联

- [机器人软件集成](../methods/robot-software-integration.md)：接口、时间戳和单位需要独立验证。
- [Zword](./zword.md)：独立的 Rust 实现案例，不是语言规范。

- [智能体工具接口](../methods/agent-tool-use-interface.md)：将 Rust 日志解析器封装为工具时，语言负责内存约束，工具接口还要约定输入格式、输出结构和错误返回。

## 参考来源

- [Rust 官方资料归档](../../sources/repos/rust-language.md)

## 继续阅读

偏好边写边学可从 [Rust by Example](https://doc.rust-lang.org/rust-by-example/)开始；查语言规则或查构建行为时分别回到 Reference 或 Cargo Book。
