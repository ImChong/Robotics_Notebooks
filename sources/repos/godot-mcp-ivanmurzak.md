# Godot-MCP：Godot 编辑器与运行时工具

- **类型：** 开源工具仓库
- **项目页：** <https://github.com/IvanMurzak/Godot-MCP>
- **作者/维护者：** Ivan Murzak
- **版本与许可：** 0.49.0；Apache-2.0，RQL/Code-Exec 依赖 PolyForm Shield 1.0.0
- **核验日期：** 2026-12-28
- **核对范围：** 固定提交 README 全文、install/connection/tools 文档、RQL 写入段落、CLI package.json、Tool_Rql.cs/Query/Mutate、GodotMcpServerView.cs 和 LICENSE；官方 ai-game.dev 首页。未逐读全部扩展或运行 Godot。
- **通读：** 已完成
- **知识节点：** [Godot-MCP：Godot 编辑器与运行时工具](../../wiki/entities/godot-mcp-ivanmurzak.md)

## 一手资料

- [固定源码或官方 MCP 文档](https://github.com/IvanMurzak/Godot-MCP/tree/fb1b1680b64a7e0cefaadcdc58a8b44abc2e0746)
- [README](https://github.com/IvanMurzak/Godot-MCP/blob/fb1b1680b64a7e0cefaadcdc58a8b44abc2e0746/README.md) · [许可证](https://github.com/IvanMurzak/Godot-MCP/blob/fb1b1680b64a7e0cefaadcdc58a8b44abc2e0746/LICENSE)

## 技术与核验

Godot 4.3+ .NET 版，推荐 .NET 10（8 仍支持），CLI Node.js 22.14+。GDScript 项目仍需 C# solution 与 NuGet；可继续写 GDScript。Addon 连接固定 9.7.3 的共享 server，Cloud 默认，Custom 本地或自托管。Tool_Rql.Run 将执行转交 MainThread，RunQuery/Mutate 分离读写；每条 mutation statement 独立校验和 undo，多语句前面已提交的修改不会因后续失败自动回滚。支持 dry_run，默认 200 目标/statement。脚本检查、C# build、截图和 game-run 提供反馈；运行时需主动 Initialize/Connect。

README 引用 RQL sandbox 约 2–3 调用/8k token vs 37 调用/169k token，不是 Godot 编辑器独立实测。Node 24 TypeScript 构建成功，project-csproj/rql/setup-mcp 三组 81 个原仓测试通过；未编译 .NET addon 或运行 Godot、服务及导出游戏。

## 使用与边界

godot-cli install-plugin 加入 addon、NuGet 与启用状态；在 .NET 编辑器选择 Custom、生成 token、启动本地服务，setup-mcp 指向同 URL。Web 导出须在同版普通非 .NET Godot 处理纯 GDScript 游戏；不代表 C# 游戏可导出。

默认本地 auth none 对同机进程开放；建议 token，避免提交 user://godot-mcp-config.json 明文 token。Cloud 错误日志可能带项目内容。C# 执行与运行时反射需最小授权。不能替代机器人仿真或实时闭环。
