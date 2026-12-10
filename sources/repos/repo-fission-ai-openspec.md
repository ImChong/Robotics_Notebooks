# Fission-AI/OpenSpec：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Fission-AI/OpenSpec
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb` 下的 `README.md`、`package.json`、`bin/openspec.js`、`src/cli/index.ts`、`SECURITY.md`、`CONTRIBUTING.md` 与 `docs-lab/README.md`。
- **通读：** 已完成
- **核对的提交：** `4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb`
- **README：** https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/README.md
- **维护方短描述：** Spec-driven development (SDD) for AI coding assistants.
- **核对结论：** 该仓库为 `@fission-ai/openspec`（v2.3.0，MIT 许可）的官方实现，提供面向 AI 编码助手的轻量级规范驱动开发（SDD）CLI 工具与技能模板，要求 Node.js >= 22.20.0。CLI 入口为 `bin/openspec.js` 调用编译后的 `dist/cli/index.js`（源码位于 `src/cli/index.ts`，基于 `commander` 按需懒加载各命令模块），通过项目内 `openspec/specs/` 与 `openspec/changes/` 目录管理 `proposal.md`、`specs/`、`design.md` 与 `tasks.md` 工件，并支持 `init`、`new change`、`instructions`、`schemas`、`store`、`workset`、`doctor` 与 `--json` 结构化输出契约。工具纯本地读写 Markdown 文件而不启动常驻后台服务（匿名遥测可通过 `OPENSPEC_TELEMETRY=0` 关闭）；本次核对基于静态文档与入口源码检查，未执行构建或 CLI 运行测试。
- [README.md](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/README.md)
- [package.json](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/package.json)
- [bin/openspec.js](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/bin/openspec.js)
- [src/cli/index.ts](https://github.com/Fission-AI/OpenSpec/blob/4c2da48f1e439ebb8666a2c13c96f7252a3b1cfb/src/cli/index.ts)
