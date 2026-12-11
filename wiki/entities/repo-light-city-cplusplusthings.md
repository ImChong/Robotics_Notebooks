---
type: entity
status: complete
project_id: repo-light-city-cplusplusthings
updated: 2026-12-11
tags:
- repo
- github
summary: Light-City/CPlusPlusThings 的独立仓库级详情；面向 C++ 初学者与进阶学习者的《C++ 那些事》系统化教程笔记与独立语法/STL 示例仓库。
code: https://github.com/Light-City/CPlusPlusThings
repository_owner: Light-City
original:
- ../../sources/repos/repo-light-city-cplusplusthings.md
sources:
- ../../sources/repos/repo-light-city-cplusplusthings.md
related:
- ../methods/ai-benchmark-evaluation.md
- ../methods/engineering-simulation-workflow.md
---

# CPlusPlusThings 仓库详情 | Light-City/CPlusPlusThings

## 一句话定义

`Light-City/CPlusPlusThings`（《C++ 那些事》）是面向入门到进阶的开源 C++ 知识体系仓库，将语言基础语义、现代 C++ 特性、GCC STL 源码剖析、并发编程与 C++ 惯用法整理为图文专题和可独立编译的教学代码片段。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| STL | Standard Template Library | C++ 标准模板库，本库 `src_analysis/stl/` 基于 GCC 4.9.1 剖析其容器与迭代器实现 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，本库在惯用法与锁管理专题重点讲解的 C++ 核心编程范式 |
| pImpl | Pointer to Implementation | 指向实现的指针，用于隐藏接口实现细节与降低编译依赖的 C++ 惯用法 |
| RTTI | Run-Time Type Information | 运行时类型识别，基础篇 `virtual/set4` 通过示例代码演示其使用与注意事项 |

## 为什么重要

机器人底层中间件（ROS/ROS 2）、运动学动力学库与高性能仿真引擎普遍以现代 C++ 编写，开发与面试均高度依赖对虚函数表、RAII、右值移动、智能指针与 STL 容器内存布局的扎实理解。`Light-City/CPlusPlusThings` 以中文为主（附英文版 README 及多语言在线站点）沉淀了一套结构清晰、配套独立 `BUILD` 样例与视频共读的 C++ 知识库，适合作为工程团队与学习者的按专题查阅手册。

## 核心机制与资料入口

全仓按学习专题拆分为多个独立目录，而不是单一软件工程：
- **基础进阶（`basic_content/`）**：逐一拆解 `const`、`static`、`this`、`inline`、`sizeof`、虚函数与抽象类（`abstract/`）、虚表指针（`vptr_vtable/`）、`extern`、`decltype` 与引用指针等高频概念，每个子目录通常含一篇说明 `README.md` 与若干演示边界情况的独立 `.cpp`/`.c` 文件。
- **实战与现代 C++（`practical_exercises/` & `cpp2.0/`）**：包含《10 日狂练》（`10_day_practice/day1`..`day10`）、重点运算符重载与模板习题，以及 C++11（变参模板、`nullptr`、`auto`、右值引用、移动语义、lambda、无序容器等）专题。
- **进阶专题与工具（`design_pattern/`、`src_analysis/stl/`、`concurrency/`、`codingStyleIdioms/`、`tool/`）**：覆盖单例/生产者消费者模式、GCC 4.9.1 STL 容器与红黑树源码分析、并发与互斥锁、C++ 惯用法（类初始化列表、枚举类、RAII、copy-and-swap、pImpl）及 `cppinsights`、`dbg-macro`、`rr` 等调试工具指引；根目录下另有 `proj/README.md` 索引实战项目。

### 知识组织结构

```mermaid
flowchart LR
  TOP["README.md / README_EN.md 课程导航"] --> BASIC["basic_content/<br/>核心关键字与虚表/多态基础"]
  TOP --> PRAC["practical_exercises/ & cpp2.0/<br/>10日练习与 C++11 特性"]
  TOP --> ADV["src_analysis/stl/ & concurrency/<br/>GCC 4.9.1 STL 剖析与并发编程"]
  TOP --> IDIOM["codingStyleIdioms/ & design_pattern/<br/>RAII / copy-and-swap / pImpl"]
  BASIC --> BUILD["独立 .cpp 示例 + Bazel BUILD / g++ / Docker 编译"]
  PRAC --> BUILD
  IDIOM --> BUILD
```

## 源码运行时序图

**不适用**：本仓库为 C++ 教程文档、面试知识整理与独立教学代码片段合集（各主题子目录提供单独的 `main()` 示例与 Bazel `BUILD` 文件以演示具体语法行为），不存在统一的主运行入口或端到端运行时系统调用链。

## 工程实践

- **三种本地编译运行方式**：`README.md` 提供 `VSCode + Bazel`（根目录包含 `WORKSPACE`，子目录含 `BUILD`）、Docker 免配置环境（`docker pull xingfranics/cplusplusthings:latest`）以及直接用 `g++` 编译单文件三种方式；同时也提供在线阅读站点 `light-city.github.io/stories_things/`。
- **版本与内容范围**：仓库内的 STL 源码剖析明确基于较早期的 **GCC 4.9.1**，`C++14/17/20` 小节在 `README.md` 中仍标注“待更新...”，阅读现代 C++ 规范细节时建议与官方 ISO C++ 标准或对应版本编译器文档对照核实。

## 局限

- 本页是对提交 `587ae71e` 的静态资料核对，未拉取 Docker 镜像、运行 Bazel 编译或逐一编译验证所有 `.cpp` 教学片段。
- GitHub API 元数据未识别出明确许可证字段（`license` 为 `None`），引用或复用大段教程文本与示例代码前需在仓库确认作者授权说明。

## 关联页面

- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)
- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)

## 参考来源

- [上游 GitHub](https://github.com/Light-City/CPlusPlusThings)
- [核对的 README](https://github.com/Light-City/CPlusPlusThings/blob/587ae71edfa7f52ae4503410d2edcfde83eff484/README.md)
- [英文 README_EN.md](https://github.com/Light-City/CPlusPlusThings/blob/587ae71edfa7f52ae4503410d2edcfde83eff484/README_EN.md)
- [纯虚函数教程 basic_content/abstract/README.md](https://github.com/Light-City/CPlusPlusThings/blob/587ae71edfa7f52ae4503410d2edcfde83eff484/basic_content/abstract/README.md)
- [档案与版本信息](../../sources/repos/repo-light-city-cplusplusthings.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
