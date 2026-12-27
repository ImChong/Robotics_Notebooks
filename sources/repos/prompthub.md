# PromptHub：本地优先的 AI 编程资产工作台

- **类型：** repo
- **代码：** https://github.com/legeling/PromptHub
- **维护者：** legeling 与贡献者；AGPL-3.0（源代码公开，非宽松许可）。
- **版本：** [v0.7.3（2026-12-24）](https://github.com/legeling/PromptHub/releases/tag/v0.7.3)，固定提交 [`9cb351ea82efa9567caea4aa05a88c80f4ff4796`](https://github.com/legeling/PromptHub/tree/9cb351ea82efa9567caea4aa05a88c80f4ff4796)。动态 main 独立于稳定版。
- **入库日期：** 2026-12-27
- **核对范围：** 官方中文 README（下载、功能、快速上手、Web、CLI、历史版本、构建、许可）、v0.7.3 发布说明、LICENSE、根与 CLI package.json；子系统文档中的 Prompt、Skill/Plugin、Rules/MCP、存储与 CLI 核心契约；CLI 入口、serve-mcp 协议、分发及只读存储相关代码。未逐文件审计整个仓库或安装桌面/CLI 完整产品，未访问真实私人库、配置 Agent 或联网模型。
- **通读：** 已完成
- **知识页：** [PromptHub](../../wiki/entities/prompthub.md)

## 原始资料与实现核对

- [README](https://github.com/legeling/PromptHub/blob/v0.7.3/README.md)、[CHANGELOG](https://github.com/legeling/PromptHub/blob/v0.7.3/CHANGELOG.md)：Electron/TypeScript/React 桌面端，独立 CLI 与自托管 Web；本机 Prompt、Skill、MCP、Plugin、Rules、版本与项目资产管理。v0.7.3 新增本地只读 MCP Server 及离线解析 AI 生图元数据（PNG/JPEG/WebP，依赖现有元数据，不是从任意图片准确反推提示词）。同版提供多平台安装包，未下载验证签名。CLI Node >=24，仓库 pnpm 9.15.0；桌面不必然附带全局 CLI，按官方独立安装或打包说明。
- [Skill / Plugin](https://github.com/legeling/PromptHub/blob/v0.7.3/docs/subsystems/skills-plugins.md)、[CLI](https://github.com/legeling/PromptHub/blob/v0.7.3/docs/subsystems/cli.md)：SQLite 管元数据及版本，完整目录包落盘；导入 Git/商店/本地目录，校验 SKILL.md、包结构、指纹及敏感内容，分发 copy 或 symlink（部分平台仅 copy）；来源更新应检测本地冲突，扫描并不证明第三方技能行为安全。[skill-command.ts](https://github.com/legeling/PromptHub/blob/v0.7.3/packages/core/src/cli/skill-command.ts) 中 distribute 映射 install-md，默认 copy；[service.ts](https://github.com/legeling/PromptHub/blob/v0.7.3/packages/core/src/cli/skill/service.ts) 先 resolveDistributionSkill、getRepoPathForSkill、validateRepoPackageInventory，再调用平台服务。项目安装默认 .agents/skills、ifExists skip，并防目标落入源目录。
- [只读 MCP 命令](https://github.com/legeling/PromptHub/blob/v0.7.3/packages/core/src/cli/serve-mcp-command.ts)、[协议](https://github.com/legeling/PromptHub/blob/v0.7.3/packages/core/src/cli/serve-mcp-protocol.ts)、[存储](https://github.com/legeling/PromptHub/blob/v0.7.3/packages/core/src/cli/serve-mcp-store.ts)：apps/cli/src/index.ts → runCli → handleServeMcpCommand → runServeMcpStdioLoop / createServeMcpDispatcher → createReadOnlyMcpStore。NDJSON/stdio JSON-RPC，协议 2025-03-26 或 2024-11-05，默认前者；4 个只读工具 search_prompts/get_prompt/render_prompt/list_folders，另有 prompts/list/get；默认检索20条、最多50，原生列表最多200，批次100项、输入行1MiB。每次请求单独以 readOnly 打开 SQLite 并关闭，维护锁或路径异常有保护。变量缺失返回结构化错误，统一变量引擎在 packages/shared/utils/prompt-variables.ts。
- **权限细节：** 源码对 isPrivate 子树做全路径逻辑排除（直接 ID/标题查找视为不存在）；hideInAll 是展示隐藏而非同级访问控制：无 folder 的 search、list_folders、prompts/list 排除隐藏子树，但明确 folder 检索及 get/render/prompts/get 仍可能读取非私密隐藏项。这是对 README/发布说明宣传语的实现级限定。私密文件夹本身不是磁盘加密；不要把 MCP 嵌入拥有秘密的库，返回公开 Prompt 内容也会进入客户端上下文。
- [同步](https://github.com/legeling/PromptHub/blob/v0.7.3/docs/subsystems/storage-sync.md)、[自托管 Web](https://github.com/legeling/PromptHub/blob/v0.7.3/docs/web-self-hosted.md)、[Rules/MCP](https://github.com/legeling/PromptHub/blob/v0.7.3/docs/subsystems/rules-mcp.md)：WebDAV/S3 单活动同步源，Web 自托管可保存独立备份快照（启动/定时只上传，显式恢复前本地安全点；版本需匹配），与在线双向同步区分。Cloudflare 旧 live-sync 路径并不等同新版备份端点。Web 端不负责本地 Agent 目录安装。

## 可复核测试与边界

在固定源码上使用 Node 24.24.0 直接导入无外部依赖的 `serve-mcp-protocol.ts`，六项断言通过：只读四工具精确名称、非法 JSON 返回 -32700、空批次及101项批次返回 -32600、已支持版本协商、未知版本回退。未运行完整 stdio/SQLite 集成测试、安装、桌面 GUI、远程同步、LLM 推理或隐私攻击测试；源码测试文件 `apps/cli/tests/serve-mcp.test.ts` 存在不等于本次已经跑过。无标准化机器人或 token 节省基准。

## 对 wiki 的映射

- [PromptHub](../../wiki/entities/prompthub.md)：工程 Agent 资产管理、明确读取与分发边界。
- [技能封装](../../wiki/methods/agent-skill-packaging.md)：复用技能不代表验证其安全和任务效果。
