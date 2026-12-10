# abhigyanpatwari/GitNexus：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/abhigyanpatwari/GitNexus
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `4c9a1337e26668a6bc4b9eb1702069b65ed633b2` 下的 `README.md`、`ARCHITECTURE.md`、`package.json`、`gitnexus/package.json`、`gitnexus/src/cli/index.ts`、`gitnexus/src/cli/analyze.ts` 与 `eval/pyproject.toml`、`eval/run_eval.py`。
- **通读：** 已完成
- **核对的提交：** `4c9a1337e26668a6bc4b9eb1702069b65ed633b2`
- **README：** https://github.com/abhigyanpatwari/GitNexus/blob/4c9a1337e26668a6bc4b9eb1702069b65ed633b2/README.md
- **维护方短描述：** GitNexus: The Zero-Server Code Intelligence Engine - GitHub - abhigyanpatwari/GitNexus: GitNexus: The Zero-Server Code Intelligence Engine
- **核对结论：** 该仓库为 Monorepo 结构，核心 CLI 与本地 MCP Server 位于 `gitnexus/`（TypeScript/Node.js 包 `gitnexus` v1.6.12，bin 入口为 `dist/cli/index.js`），前端图谱浏览器位于 `gitnexus-web/`，评测套件位于 `eval/`（Python SWE-bench 评测）。索引阶段通过 `gitnexus analyze` 触发 `runFullAnalysis` 与 19 阶段管道将 AST（Tree-sitter）及调用/依赖关系写入本地 `.gitnexus/` 下的嵌入式图向量库 LadybugDB，并注册至 `~/.gitnexus/registry.json`；查询层复用 `LocalBackend` 同时暴露 stdio MCP、`gitnexus serve` HTTP API 与命令行工具。仓库采用 `PolyForm Noncommercial 1.0.0` 许可，商用需另行授权；本次核对仅基于静态源码与文档阅读，未执行构建、索引或评测运行。
- [README.md](https://github.com/abhigyanpatwari/GitNexus/blob/4c9a1337e26668a6bc4b9eb1702069b65ed633b2/README.md)
- [ARCHITECTURE.md](https://github.com/abhigyanpatwari/GitNexus/blob/4c9a1337e26668a6bc4b9eb1702069b65ed633b2/ARCHITECTURE.md)
- [gitnexus/package.json](https://github.com/abhigyanpatwari/GitNexus/blob/4c9a1337e26668a6bc4b9eb1702069b65ed633b2/gitnexus/package.json)
- [gitnexus/src/cli/index.ts](https://github.com/abhigyanpatwari/GitNexus/blob/4c9a1337e26668a6bc4b9eb1702069b65ed633b2/gitnexus/src/cli/index.ts)
