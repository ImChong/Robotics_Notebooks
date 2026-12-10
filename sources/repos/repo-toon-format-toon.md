# toon-format/toon：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/toon-format/toon
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `ea4639093ee9a1496f8998fa6e28a21a099dc1a0` 提交下的 `package.json`、`SPEC.md`、`docs/cli/index.md`、`docs/ecosystem/implementations.md`、`docs/ecosystem/research.md`、`benchmarks/README.md`、`benchmarks/results/retrieval-accuracy.md`、`packages/toon/src/index.ts`、`packages/cli/src/entry.ts` 与 `packages/cli/src/index.ts`。
- **通读：** 已完成
- **核对的提交：** `ea4639093ee9a1496f8998fa6e28a21a099dc1a0`
- **README：** https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/README.md
- **维护方短描述：** 🎒 Token-Oriented Object Notation (TOON) – compact, human-readable serialization of JSON data for LLM prompts. TypeScript SDK, CLI, benchmark…
- **文档段落：** packages/toon、CLI Reference、Implementations、Research、Benchmarks
- **核对结论：** 该仓库（MIT 许可，v4.4.0 pnpm Monorepo）是面向大语言模型提示词的紧凑型序列化格式 TOON（Token-Oriented Object Notation）的官方 TypeScript/JavaScript SDK、CLI 与基准评测仓库。核心库 `@toon-format/toon`（`packages/toon/src/index.ts`）提供 `encode`、`decode`、`encodeLines`、`decodeFromLines` 与流式解码 API，对结构一致的对象数组采用 CSV 式表格化编码以减少重复键名 Token；命令行工具 `@toon-format/cli`（`packages/cli/src/entry.ts` -> `mainCommand`）支持按扩展名或参数自动在 JSON 与 TOON 间流式转换、自定义分隔符（`,` / `\t` / `|`）及 `--stats` Token 统计，并附带与 JSON/YAML/XML/CSV 的 Token 效率及检索准确率基准测试集。
- [package.json](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/package.json)
- [packages/toon/src/index.ts](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/packages/toon/src/index.ts)
- [packages/cli/src/index.ts](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/packages/cli/src/index.ts)
- [docs/cli/index.md](https://github.com/toon-format/toon/blob/ea4639093ee9a1496f8998fa6e28a21a099dc1a0/docs/cli/index.md)
