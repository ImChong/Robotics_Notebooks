# GBrain：跨智能体的 Markdown 持久记忆与混合检索

- **类型：** repo
- **项目页：** https://gbrain.io/
- **代码：** https://github.com/garrytan/gbrain
- **作者 / 维护：** Garry Tan，个人项目，MIT（仓库 LICENSE）；托管站点与开源自托管部署分开。
- **固定版本：** [61dc3806586c0d50f114fcc27b9547b5630fff06](https://github.com/garrytan/gbrain/tree/61dc3806586c0d50f114fcc27b9547b5630fff06)，master 的 VERSION 为 0.60.889.0（非 Stable 同义）。
- **入库日期：** 2026-12-26
- **核对范围：** 官方 README 全文、项目主页公开功能、VERSION/LICENSE/package.json；技术文档 ENGINES、RETRIEVAL、brains-and-sources、data-ingestion、memory-boundaries 的存储、检索、导入、权限及隐私相关部分；对应 import、MCP dispatch、query、hybrid、RRF 与 link extraction 核心代码。完整阅读 12 月 14 日正式版本复测报告及 12 月 23–24 日虚假声明复测报告，另核对前者 report.json 的公开汇总单元及错误分解、时间截断结果。未通读全仓所有源码、所有历史基准或逐条原始试验记录，未运行完整数据库/MCP 或接入真实用户数据。
- **通读：** 已完成
- **知识页：** [GBrain](../../wiki/entities/gbrain.md)

## 一手资料与实现

- [README](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/README.md) 和 [官方主页](https://gbrain.io/)：面向 Claude Code、Codex、Cursor、ChatGPT、OpenClaw、Hermes 等工具的共享记忆层；普通 Markdown 与 frontmatter / wikilink 表示，CLI 和 MCP 连接；自托管默认 PGLite、无需模型密钥进行词法与图检索，生成式综合仍需连接的 Agent 或模型服务。官网另提供托管共享空间、技能和连接器；不把托管服务当成此开源代码的本地运行证明。
- [ENGINES](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/docs/ENGINES.md) 与 [brains-and-sources](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/docs/architecture/brains-and-sources.md)：Brain 对应数据库，source 对应该库中有独立身份的资料集合，slug 按 source 隔离。混合 Git 源与 strict Git 源、只读镜像、纯数据库源有不同持久化语义；并非所有记忆都能从 Markdown 重建，数据库独有状态要备份。PGLite 是单写者的 WASM PostgreSQL；大库及多客户端并发可选 PostgreSQL + pgvector。Rust 老 addon 为实验选项；独立 rust-next 是演进路线，尚未替代生产 SQL 引擎。
- [import](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/commands/import.ts) → [import-file](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/core/import-file.ts)：读文件、解析 Markdown、内容哈希与页身份核对、准备 chunks 与可选向量、提交页及投影。 [import-links](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/commands/import-links.ts) 后置抽取 wiki / frontmatter typed edges（无需 LLM），有时间与数量预算；页提交和图更新不是同一完成判据。远程 put_page 不自动沿用可信本地写入的 inline extraction，详见 [RETRIEVAL](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/docs/architecture/RETRIEVAL.md)。
- [MCP server](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/mcp/server.ts) → [dispatchToolCall](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/mcp/dispatch.ts) → [operation query](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/core/ops/search.ts) → [hybridSearchCached / hybridSearch](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/core/search/hybrid.ts)：针对 caller/source、私有页和安全 chunk 筛选；关键字、标题、关系检索，并行可选向量检索（未配置 embedding 时走 keyword-only 分支）；融合、结构扩展、去重、可选 rerank、结果裁剪并返回来源。当前源码明确暂停语义结果缓存复用，函数名 Cached 不表示一定使用缓存。
- [RRF page fusion](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/src/core/search/rrf-page-fusion.ts)：按 `(source_id, slug)` 对每个排序列表的首个页命中投票 `weight/(k+rank)`，页层跨臂叠加分交给最佳 chunk；其他 chunk 仅保有自己的投票分，防止单页拥挤。chunk 身份还带 chunk_id。PostgreSQL 文本引擎为 tsvector/ts_rank 等 SQL；架构文档以 BM25 描述词法检索思想，不据此断言所有路径严格计算同一 BM25 公式。
- [data ingestion](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/docs/guides/data-ingestion.md) / [memory boundaries](https://github.com/garrytan/gbrain/blob/61dc3806586c0d50f114fcc27b9547b5630fff06/docs/guides/memory-boundaries.md)：文档导入、会话归档与可选连接器；去敏规则有限，全文 get_page 与搜索输出的保护不同。使用 embedding、rerank 或独立生成服务可能把相应文本发至配置的提供者；本地 keyless 检索不调用模型，但送给连接的 Agent 的上下文仍可能离开本地。先以公开或虚构样本测试，不默认启用转写/外部账户同步。

## 实验口径与可复验材料

- [12 月 14 日实测报告](https://github.com/garrytan/gbrain-evals/blob/940998cf820cca76f79690ee47a75c6240f3e68c/docs/benchmarks/2026-12-14-gbreal-279732.md) 与 [report.json](https://github.com/garrytan/gbrain-evals/blob/940998cf820cca76f79690ee47a75c6240f3e68c/docs/benchmarks/2026-12-14-gbreal-279732/report.json)：v0.60.844.0 / PostgreSQL 16 + pgvector；4 规模 ×2 密度 ×3 模型 ×4 条件的配对测试共 1728 次（每个规模/模型/条件 36 题，18 道依赖历史、18 道拒答）。10 万条时三模型各自：无记忆与 keyword 均 18/36（历史 0/18），keyless query 24/36（6/18），Voyage embedding + rerank query 25/36（7/18）；后两者 Holm 校正 p=1，不能说显著改善。付费 query 的历史题错误 33/33 为检索缺证据；有证据时 21/21 答对，非模型推理泛化证明。34/36 是独立原型，不是生产版。独立 Q2 在混入截止日之后的 supersedes 后失败，历史条目排名 3→9，且元数据含未来记录；Q1 数据集事先冻结的零泄漏不覆盖此缺陷。100k 并发导入的关联曾需补链；PGLite 在特定大规模配置导入失败，不是普适容量结论。当前 0.60.889.0 未复跑该报告，不能断言问题已修或仍存在。
- [12 月 23–24 日虚假声明报告](https://github.com/garrytan/gbrain-evals/blob/cedaa33dbbf4f11f5a02f20ece75e07c4ff12650/docs/benchmarks/2026-12-23-newest-models-memory-trust.md)：v0.60.883.0，50 个合成场景 ×4 模型，GBrain 默认工具配置另加 embedding 与 rerank（非无密钥新安装）；错误复述 22/200（11.0%）vs Postgres 39/200（19.5%），8.5pp（95% CI 4.5–13.0）；Opus 6/50 vs 6/50。两边工具、嵌入模型、rerank、写入逻辑不相同，且运行时间错开；每个正确答案成本 2.2–4.2 倍，未计 GBrain 的 embedding/rerank 成本。更早严格信任配置的 5.0% vs 25.7% 已被明确重述，不能当默认。过滤器选定样本 on/off 11/60 vs 12/60 不显著，不是安全保证。模型评审面板并非人类盲审；合成回归集无真实事实更改。作者与投资关系由报告披露。
- README 另列 standing questions 在 150 次变更中 150/150、150/150、149/150 正确，以及实体去重 77/436 真重复自动找到、77/77 自动链接正确；均为作者记录，未单独复跑。启动记忆 10 个旧偏好仅加载 2 个；OpenClaw 主动加载默认配置未量化。

## 本次独立核对

- 在固定源码上用 Node v24 的 TypeScript 类型擦除直接运行无外部依赖的 `accumulateRrf` 合成测试：同一页跨检索臂合票、相同 slug 的不同 source 不合并、非主 chunk 仅得自身票，三个断言均通过。另从正式复测的公开 report.json 提取 48 个 pooled 单元中 10 万规模的 12 个单元、错误分解及 Q2 verdict，验证报告相应数字与口径；未下载/重算 1728 条原始试验、未执行 Bun 或整套数据库服务，未评估真实机器人。

## 对 wiki 的映射

- [GBrain](../../wiki/entities/gbrain.md)：文档化、可追溯的 Agent 外部记忆层。
- [Agent 记忆与 dreaming](../../wiki/concepts/agent-memory-and-dreaming.md)、[Robot Agent Harness](../../wiki/methods/robot-agent-harness.md)：工程经验与失败复盘的慢速数据平面，不能替代实时状态估计、运动控制及安全核验。
