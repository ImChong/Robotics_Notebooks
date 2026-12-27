# Context Mode Engine：本地工具输出隔离与可检索上下文

- **类型：** repo
- **项目页：** https://contextmode.ai/engine
- **代码：** https://github.com/mksglu/context-mode
- **作者：** Mert Koseoglu（个人维护）；Elastic License 2.0（ELv2，源码可见，自用免费，托管第三方服务受限制，非 MIT / Apache 许可证）。
- **固定版本：** [8733ce4b1bdbecb422049979792a51c7014f6b23](https://github.com/mksglu/context-mode/tree/8733ce4b1bdbecb422049979792a51c7014f6b23)，package.json 2.2.25 / Node >=24.15.0。README 和 stats.json 日期 2026-12-26；stats.json 44,507 星，1,335,306 npm 下载（不等于安装人数，仓库宣传四舍五入）。
- **入库日期：** 2026-12-27
- **核对范围：** 官方项目主页及 sandbox/benchmark 说明、完整 README、仓库 docs/how-it-works.md、docs/tools.md、Codex 安装文档；LICENSE 与 package.json 许可/版本；核心 constants、dispatch、execute、spawn、cap、chunk、indexText、SQLite db/fts、search 代码及公开 benchmark JSON 的 66 条结果。未阅读全仓所有文件、全部外部文档或重新运行所有基准；未在真实 Agent 中安装 hooks/接入私人数据或使用付费 Gateway。
- **通读：** 已完成
- **知识页：** [Context Mode](../../wiki/entities/context-mode.md)

## 一手技术资料

- [README](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/README.md) / [官方本地 Engine](https://contextmode.ai/engine)：本地插件由 hooks、9 项 MCP 工具、SQLite 索引、三个管理 skill 组成。当前文档列出 Claude Code、Codex 等 11 个客户端，适配能力不完全相同。独立托管 Gateway 另需账号与订阅，整个会话/跨客户端共享及美元成本实验属于该产品，不与本地插件字节指标混用。
- [运行机制](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/docs/how-it-works.md) / [工具](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/docs/tools.md)：PreToolUse 在支持的宿主中将大文件读取或网络/倾向产生大量输出的匹配调用重定向到 ctx_*；已执行的 host tool 通过 PostToolUse 归档超过 4,096 B 的输出并返回短指针，范围读取/Skill 指令等有例外。`ctx_execute` 在项目目录通过参数数组启动普通本地子进程，仅 stdout/stderr 结果进入处理层；超过 16,384 B 的完整输出会索引并返约 4,096 B 预览（其他 metadata 及指针占预算），并非每个执行都索引。若程序自己读大数组只 print 统计值，原输入不会自动成为工具输出归档；保留至文件或显式索引。`ctx_batch` 执行、索引输出再查找；`ctx_index` 主动索引资源；`ctx_search` 相关/按序找回；`ctx_resume` 恢复有限日志状态。`ctx_stats/doctor/upgrade/purge` 统计、诊断、管理及删除。
- [常量](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/contracts/constants.ts) / [hook dispatch](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/hooks/dispatch.ts) / [execute](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/tools/execute.ts) / [spawn](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/sandbox/spawn.ts)：硬输出上限 16,384 B（直接执行长输出预览 4,096 B），PostToolUse 阈值 4,096 B、选段基础预算 96 B、额外指针/JSON 形状信息另有预算；时间上限 600 s，超时终止子进程组，采集上限另有保护。UTF-8 限长不切断字符。Hook 异常回退 allow 并记录错误，非安全 fail-closed 层。
- [索引](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/index/text.ts)、[chunk](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/index/chunk.ts)、[fts](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/store/fts.ts) 与 [search](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/src/core/tools/search.ts)：chunk 上限 4096 B，Markdown 标题与代码块结构感知；本机 Node 自带 SQLite，WAL、busy timeout 5s；词干与 trigram 两个全文索引，BM25、项目范围时间排序及 RRF 融合（k=60），先会话/工作树分层和全词匹配，默认 worktree，5 条/页，普通片段 800 B。支持以源句柄按序读回。不是向量模型，也没有把所有旧对话原样注回。日志压缩恢复块预算 2048 B，仍需要 Agent 查询。
- [Codex 安装文档](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/docs/install/codex.md)：plugin/CLI setup 负责 MCP、hooks、skills；setup 前备份，按宿主内容哈希登记 hook 信任，更新后重新信任；`doctor` 核对。不能将其当作跳过授权；实际支持及生效受版本影响。所谓 sandbox 指模型上下文隔离，子进程仍可能访问用户文件、网络、环境（只过滤部分 preload），保留宿主安全权限；本地索引可能含敏感日志，按需 purge，不能把 source scope 当作安全 ACL。

## 评测与独立核对

[公开 benchmark JSON](https://github.com/mksglu/context-mode/blob/8733ce4b1bdbecb422049979792a51c7014f6b23/bench/results/2026-11-01-darwin-arm64.json) 为 2026-11-01、2.0.0-next.23+dev（16a4bcc5，dirty=true）、Apple M1 Pro/32GB/Node26.8.1、每案5次中位数。在其66条结果中，根据作者 headline 规则选 raw_bytes 中位数≥10KiB 且不含 e-continuity 的36条；独立用 Python 对每条 `100*(1-ctx_bytes/raw_bytes)` 算中位数为 99.35534%，与99.4%一致；分组 a sandbox 19条99.51%、b retrieval 3条77.25%、c batch 2条93.11%、d externalize 4条98.33%、f hook redirect 7条99.80%、g session total 1条98.84%。作者的完整 session 行 281,261 B→3,266 B；实验字节不是 token 计数（估计4 B/token）、费用、质量或真实机器人控制延迟。长会话 442,893 B→2,019 B 为恢复块而非等信息完整还原。文档另称小任务固定 prompt 约2000 token；不假定所有场景获益。以上由历史 benchmark 记录复算，不是2.2.25当前运行实测。

本次对固定源码用 Node v24 直接运行纯 TS 及 SQLite 模块（隔离临时目录、未启动宿主 hooks）：capBytes Unicode 边界、chunkText 的 4096 B 限制、indexText 后按 source 查原始尾部、runProcess 简短 JSON stdout、ftsQuery 命中24,027 B合成日志末尾 `ERR-ROBOT-42 joint timeout` 并隔离另一会话同名错误，均通过。不代表安装、全功能、隐私防护或长任务质量的独立复现。

## 对 wiki 的映射

- [Context Mode](../../wiki/entities/context-mode.md)：长时程工程 Agent 的上下文数据面；和 [GBrain](../../wiki/entities/gbrain.md) 的持久知识记忆互补。
- [Agent 工具接口](../../wiki/methods/agent-tool-use-interface.md)、[Coding Agent 验证闭环](../../wiki/methods/coding-agent-verification-loops.md)：工具执行、结果保全、回溯和证据验收应分离。
