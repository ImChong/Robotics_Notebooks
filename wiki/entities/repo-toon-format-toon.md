---
type: entity
status: complete
project_id: repo-toon-format-toon
updated: '2026-12-10'
tags:
- repo
- github
summary: toon-format/toon 的独立仓库级详情；面向 LLM 提示词设计的紧凑型结构化格式 TOON 的官方 TypeScript SDK、流式 CLI 工具与 Token 效率/检索准确率基准库。
code: https://github.com/toon-format/toon
repository_owner: toon-format
original:
- ../../sources/repos/repo-toon-format-toon.md
sources:
- ../../sources/repos/repo-toon-format-toon.md
related:
- ../methods/agent-tool-use-interface.md
- ../methods/coding-agent-verification-loops.md
---

# toon 仓库详情 | toon-format/toon

## 一句话定义

`toon-format/toon` 是 Token-Oriented Object Notation（TOON）的官方参考实现仓库（Monorepo v4.4.0），提供可在 LLM 上下文中以更少 Token 表达 JSON 结构化数据的 TypeScript 编解码库 `@toon-format/toon`、流式命令行工具 `@toon-format/cli` 与对比基准测试套件。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| TOON | Token-Oriented Object Notation | 面向大语言模型提示词的紧凑、人类可读 JSON 替代序列化格式 |
| CLI | Command-Line Interface | `@toon-format/cli` 命令行工具，支持 stdin/stdout 流式编解码与 `--stats` 统计 |
| CSV | Comma-Separated Values | 表格化纯文本格式；TOON 对同构对象数组借鉴了声明表头字段的表格化压缩思想 |
| LLM | Large Language Model | 大语言模型；TOON 通过减少重复 JSON 键名与引号标点降低提示词上下文开销 |

## 为什么重要

在多步具身智能规划、长轨迹日志回放与 Tool-Use 上下文中，将大量同构对象列表（如传感器遥测表、文件清单、实验表格）序列化为标准 JSON 会产生海量重复键名与引号 Token。TOON 在保留无损往返（round-trip）与嵌套表达能力的同时将同构数组折叠为类似 `users[2]{id}:` 的紧凑表格语法，并给出可复现的 Token 统计与 LLM 检索准确率对比评测。

## 核心机制与资料入口

- **核心编解码库（`packages/toon/src/index.ts`）**：
  - 编码：`encode()` 与流式行生成器 `encodeLines()` 先执行 `normalizeValue()` 与可选 `applyReplacer()`，再经 `encodeJsonValue()` 输出缩进/表格混排字符串；支持逗号 `,`、制表符 `\t` 与竖线 `|` 三种行分隔符。
  - 解码：`decode()`、`decodeFromLines()` 与流式解码 `decodeStream()` / `decodeStreamSync()` 通过逐行扫描与事件构造器 `buildValueFromEvents()` 增量还原 `JsonValue`，并在 `--strict` 模式下对数组长度和字段列数进行结构校验（异常抛出 `ToonDecodeError`）。
- **流式 CLI 工具（`packages/cli/src/entry.ts`、`packages/cli/src/index.ts`）**：入口调用 `runMain(mainCommand, cliOptions)`，依据输入文件后缀（`.json` 编码 / `.toon` 解码）或 `--encode` / `--decode` 标志自动分派 `encodeToToon()` 与 `decodeToJson()`，全程采用流式读写以避免大文件整串驻留内存。
- **规范、多语言生态与基准（`SPEC.md`、`docs/`、`benchmarks/`）**：规范文档同步指向 `toon-format/spec`（v4.4），`docs/ecosystem/implementations.md` 索引了 Python、Go、Rust、.NET、Java 等官方与社区实现；`benchmarks/` 从 Token 消耗与 244 道数据检索题目准确率两个维度对比 TOON、JSON、压缩 JSON、YAML、XML 与 CSV。

### 项目流程

```mermaid
flowchart LR
    JSON["输入 JSON / JS 对象"] -->|"normalizeValue() + applyReplacer()"| Enc["encodeLines() / encodeJsonValue()"]
    Enc -->|"同构数组表格化 / 嵌套缩进"| TOON["TOON 紧凑文本 (.toon)"]
    TOON -->|"decodeStream() 事件流解析"| Dec["buildValueFromEvents() + 严格校验"]
    Dec -->|"无损还原"| Out["JsonValue / 标准化 JSON"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "用户 / Shell 管道"
    participant Entry as "entry.ts -> mainCommand (cli/src/index.ts)"
    participant Conv as "conversion.ts (encodeToToon / decodeToJson)"
    participant Lib as "@toon-format/toon (toon/src/index.ts)"

    User->>Entry: 执行 toon input.json -o output.toon [--stats]
    Entry->>Entry: 校验 indentSize 与 assertDelimiter(delimiter)
    Entry->>Entry: detectMode() 判定 encode 或 decode 模式
    alt mode == encode
        Entry->>Conv: encodeToToon(input, output, delimiter, indentSize, shouldPrintStats)
        Conv->>Lib: encodeLines(data, options) 逐行流式生成 TOON
        Lib-->>Conv: 增量输出行流并按需统计 Token 节省比例
    else mode == decode
        Entry->>Conv: decodeToJson(input, output, indentSize, strict)
        Conv->>Lib: decodeStream() / decodeFromLines() 校验并流式写出 JSON
    end
    Conv-->>User: 写入目标文件或 stdout
```

*图依据：`packages/cli/src/entry.ts`、`packages/cli/src/index.ts`、`packages/toon/src/index.ts` 与 `docs/cli/index.md`。*

## 工程实践

- **适用数据结构边界**：`benchmarks/results/token-efficiency.md` 与 `retrieval-accuracy.md` 明确展示了数据结构的影响——在同构表格比例高的数组/映射数据集上 TOON 较标准 JSON 显著节省 Token；而在无表格特征的深层嵌套配置中，紧凑 JSON（无多余空白）可能更短。
- **输入输出角色差异**：`docs/ecosystem/research.md` 引用的实证研究提示，TOON 作为模型**输入**格式通常能减少 Token 并保持高检索准确率，而要求小模型零样本**生成**格式合法的 TOON 输出则存在一定语法失真率（随模型参数规模增大而缩小）。
- **构建与测试环境**：Monorepo 采用 `pnpm@12.16.1`、`tsdown` 与 `vitest`；基准测试运行检索准确率脚本需配置对应模型 API Key。

## 局限

- 本页基于固定提交 `ea4639093ee9` 的 Monorepo 源码、CLI 入口与基准报告静态核对，未在本环境执行 `pnpm test`、`pnpm build` 或重跑 LLM 准确率基准实验。
- `toon-format/toon` 仓库聚焦 TypeScript/JavaScript 主实现与基准，其余语言实现与完整规范正文分别托管在各自关联仓库中。

## 关联页面

- [agent-tool-use-interface](../methods/agent-tool-use-interface.md)
- [coding-agent-verification-loops](../methods/coding-agent-verification-loops.md)

## 参考来源

- [上游 GitHub](https://github.com/toon-format/toon)
- [package.json](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/package.json)
- [packages/toon/src/index.ts](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/packages/toon/src/index.ts)
- [packages/cli/src/index.ts](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/packages/cli/src/index.ts)
- [docs/cli/index.md](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/docs/cli/index.md)
- [档案与版本信息](../../sources/repos/repo-toon-format-toon.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
