---
type: entity
project_id: pdfcraft
code: https://github.com/storytold/pdfcraft
repository_owner: storytold
project: https://getartcraft.com/apps/pdfcraft
tags: [repo, rust, document-processing, developer-tools]
status: complete
updated: 2026-12-17
summary: "PdfCraft 是 Rust PDF 工具，支持本地查看、批注与页级编辑，也可用 CLI 和可选 MCP 串接文档验收。"
original: ../../sources/repos/pdfcraft.md
sources:
  - ../../sources/repos/pdfcraft.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
---

# PdfCraft：Rust PDF 阅读、编辑与自动化 | PdfCraft: PDF Reading, Editing, and Automation in Rust

## 一句话定义

PdfCraft 是一个开源 PDF 工作台：桌面和 Web 版用于查看、批注与页面整理，CLI 可把结构检查、文字提取或页级操作接入批处理。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| PDF | Portable Document Format | 输入输出文档格式 |
| CLI | Command-Line Interface | 批处理与检查入口 |
| MCP | Model Context Protocol | 可选的本地工具接口 |
| OCR | Optical Character Recognition | 从扫描图像识别文字，覆盖能力有限 |

## 为什么重要

整理工程手册时，可把按页抽取、合并和页数检查写成可重跑的流程，不必在每次审阅时重新点选。PDF 内容提取与视觉校对仍需分开，尤其是扫描版、复杂表格和多栏公式。

## 核心机制

桌面与 Web 的界面用 egui，Web 端编译为 WebAssembly；命令行与可选 MCP 走本地自动化接口。各端共享文档引擎，管理对象层、会话、编辑历史与保存；渲染仍使用 hayro。对象层以写时复制保存编辑覆盖，支持增量写入，但这不是隐私擦除保证。

```mermaid
flowchart LR
    A["桌面或 Web 界面"] --> E["共享文档引擎"]
    C["CLI 或可选 MCP"] --> T["结构化工具调用"]
    T --> E
    P["本地 PDF"] --> E
    E --> D["对象解析、编辑和版本历史"]
    E --> R["渲染或文本提取"]
    D --> O["保存或导出 PDF"]
    R --> J["预览、文字或结构化结果"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as 调用方
    participant C as pdfcraft-cli
    participant A as Automation
    participant E as 文档引擎
    U->>C: run --script steps.json --root DIR --report
    C->>C: 校验参数并读取 JSON 步骤
    C->>A: 建立一次工具会话并设置目录
    loop 按顺序处理到第一个失败
        C->>A: 按工具名与 JSON 参数执行
        A->>E: 执行文档工具，例如打开文档
        E-->>A: 工具结果或错误
        A-->>C: 结构化内容或错误
    end
    C-->>U: 输出逐步报告和退出状态
```

图对照固定版本的 `main.rs` 和 `run.rs`。报告记录成功、错误和跳过；前面已经完成的步骤不应视为被回滚。

## 工程实践

- 只读验收可以先用 `pdfcraft-cli info manual.pdf` 看页数、表单字段和解析警告，再用 `pdfcraft-cli text manual.pdf --page 3` 提取该页文字，和渲染结果对照。
- 一次性流程用 CLI 即可。需要给智能体接入时再显式启动 MCP，设置独立读写目录；默认不会自行启动 MCP 服务。
## 局限与风险

项目仍属早期版本。现有内容的可靠改字（特别是中日韩文字和从右到左的排版）、非拉丁 OCR、复杂办公文档转换和完整标准验证仍有限。消除敏感内容时，应用移除功能并复验导出结果，不能只画遮盖层。以上为源码与文档核对，未在本机运行。

## 关联页面

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：区分工具发现、参数校验、实际文件操作和授权。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：用可检查的逐步结果和退出码验收批处理。

## 参考来源

- [PdfCraft 官方文档及固定源码核对](../../sources/repos/pdfcraft.md)。

## 推荐继续阅读

- [PdfCraft Releases](https://github.com/storytold/pdfcraft/releases)：按系统检查实际分发文件与校验值。
