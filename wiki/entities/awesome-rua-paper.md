---
type: entity
project_id: awesome-rua-paper
tags: [repo, robot-use-agent, database, research-tool]
status: complete
updated: 2026-12-29
summary: "一个以 YAML 为可审核事实源、SQLite 为查询层的 RUA 文献和工程资源索引，支持结构化导出、全文检索、标签与热度追踪。"
project: https://ztxtech.github.io/awesome-rua-paper/
code: https://github.com/mikamikasuki/awesome-rua-paper
repository_owner: mikamikasuki
original: ../../sources/repos/awesome-rua-paper.md
sources:
  - ../../sources/repos/awesome-rua-paper.md
  - ../../sources/sites/awesome-rua-paper.md
related:
  - ./awesome-robot-use-agent.md
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
  - ../overview/robot-use-agent-december-2026-map.md
---

# Awesome RUA Papers：数据库驱动的机器人使用智能体研究索引

## 一句话定义

Awesome RUA Papers 是机器人使用智能体及相关全双工、实时调度研究的结构化目录。它由策展 YAML、指标快照和标签词表构建 SQLite、JSON、CSV、README 与网站页面；任务是发现和组织研究材料，而非训练或执行机器人策略。核对提交 [0219383](https://github.com/mikamikasuki/awesome-rua-paper/tree/02193832d4544dfa6a1b1805afb818482b430286)。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 使用机器人接口达成任务目标的智能体 |
| CLI | Command-Line Interface | 目录构建、查询与校验命令 |
| FTS5 | Full-Text Search 5 | SQLite 全文检索扩展 |
| CSV | Comma-Separated Values | 表格化导出格式 |
| DOI | Digital Object Identifier | 文献标识与去重入口 |

## 为什么重要

把单次查资料变成可审查的索引：保存首发日期、作者、venue 与其类型、官方 URL、摘要、标签及额外资源链接；当出现新论文或旧数据更新时，可从结构化记录定位差异。它还把引文与社交指标从主条目独立出来，避免更新热度时误改论文身份。

## 核心原理

- 五个来源类别是期刊/预印本（journal）、会议（conference）、博客、社媒、视频。journal 包含预印本，不代表其中所有条目均同行评审。
- 六类标签为 topic、interface、media、system、artifact、platform；每条条目必须含 topic 标签，社媒和视频另要求 platform 标签。格式、标识、日期与重复项由 validator 检查，额外资源链接与外部评测基准分开。
- 定期更新引文及社媒信号，并根据 `2 × log10(1 + citation_count) + Σ w_i × log10(1 + signal_i)` 四舍五入到一位小数计算热度。其中 GitHub stars 权重 2.2、forks 0.5。阈值 cold <5、warm 5–11.9、hot 12–19.9、blazing ≥20。它衡量受关注程度，不是成功率，也不是随时间自然衰减的榜单。
- arXiv discovery 可按基准 ID、规范 URL、标题去重生成候选 YAML；自动生成的 TLDR 与标签应审查。官方每日发现工作流是提交审查 PR 的机制，不等于所有候选都被核实。

```mermaid
flowchart LR
  Y["entries YAML：审查后的主记录"] --> V["校验、去重及标签检查"]
  T["taxonomy.yml：六维标签"] --> V
  M["metrics.yml：引用与互动快照"] --> V
  V --> B["build_all 编译"]
  B --> S["SQLite 与 FTS5"]
  B --> J["JSON、CSV、统计"]
  B --> W["README、标签参考、网站 Markdown"]
  S --> Q["本地 CLI 组合查询"]
  W --> H["网页检索、主题、图谱"]
  Q --> O["打开原始来源复核"]
  H --> O
```

## 源码运行时序图

依据实际 [CLI](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/cli.py)、[build](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/build.py)、[store](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/store.py) 模块。

```mermaid
sequenceDiagram
  participant U as 研究者
  participant C as CLI main
  participant B as build_all
  participant Y as 条目 YAML 与指标
  participant D as store.write_database
  participant A as README、exports、site
  U->>C: python -m rua_awesome validate
  C->>Y: 校验字段、日期、标签、重复身份
  Y-->>C: 校验报告
  U->>C: python -m rua_awesome build
  C->>B: command_build
  B->>Y: 读取、校验并合并快照
  B->>D: 写 entries、tags、entry_tags、metrics 与 FTS5
  B->>A: 生成导出及网站内容
  U->>C: query 过滤、搜索、排序
  C->>D: query_rows 只读 SQL / FTS5
  D-->>C: 匹配记录
  C-->>U: 表格或 JSON
```

## 评测／核对结果

固定快照为 141 条：55 journal（含预印本）、35 conference、27 blog、16 social、8 video。实际本地执行 `validate`（141 条通过）、`build`（成功生成原始目录与 SQLite）、`query --source journal --search robot-use --limit 2 --json`（返回两条记录）、官方 `pytest -q` 全部通过。仅验证索引工程代码与数据一致性，不是索引内论文结论的独立复现。

## 工程实践

- 官方 README 中 SQLite、JSON 与 CSV 是可直接使用的结构化快照。读者可按 arXiv、DOI 或规范化 URL 去重后，与自身知识库的已有条目匹配。
- 以 `--source journal --venue-type preprint` 区分预印本与同行评审来源，以 `--tag`、`--search` 选出技术相关候选，而不是按 heat 高低判断技术路线优劣。
- 与[Awesome Robot Use Agent](awesome-robot-use-agent.md) 的三轴浏览配合：先从后者理解执行范式、演进与接口，再从本页数据中构建可审核候选集，核查论文、源码、模型与真实机器人评测。

## 局限与风险

- MIT 是代码许可，CC0-1.0 是策展数据和文档许可；不自动转移所链接论文、代码、模型和图像版权。
- 引文和社交指标存在更新周期、来源差异及缺失数据；冷门不等于效果差，热度公式不提供物理安全保证。
- 此次未运行在线 crawlers、实时指标刷新、发布流程、完整网页交互测试或真机评测；原文归档的通读范围为索引本身，不是所有外链论文。
- 网站与用户所给 GitHub 入口皆可访问；更新后需以新的固定 snapshot 重新核对条目及元数据。

## 关联页面

- [Awesome Robot Use Agent](awesome-robot-use-agent.md)
- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)
- [RUA 项目地图](../overview/robot-use-agent-december-2026-map.md)

## 参考来源

- [官方网站](https://ztxtech.github.io/awesome-rua-paper/)
- [用户给出的 GitHub 仓库](https://github.com/mikamikasuki/awesome-rua-paper)
- [官方数据模型](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/docs/DATA_MODEL.md)
- [仓库核对记录](../../sources/repos/awesome-rua-paper.md)
- [网站核对记录](../../sources/sites/awesome-rua-paper.md)

## 推荐继续阅读

从[官方策展规范](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/docs/CURATION.md)理解来源层级；再进入[智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)验证系统的闭环物理表现。
