# Unity-MCP：AI Game Developer 编辑器桥接

- **类型：** 开源工具仓库
- **项目页：** <https://github.com/IvanMurzak/Unity-MCP>
- **作者/维护者：** Ivan Murzak
- **版本与许可：** 2.3.0；Apache-2.0，RQL/Code-Exec 依赖 PolyForm Shield 1.0.0
- **核验日期：** 2026-12-28
- **核对范围：** 固定提交 README 全文、安装、连接、默认工具、benchmark 与 CLI 指南、package.json、RQL Query/Mutate、McpServerManager 相关源码及 LICENSE；官方 ai-game.dev 首页。未逐读所有扩展、外链视频或运行 Unity。
- **通读：** 已完成
- **知识节点：** [Unity-MCP：AI Game Developer 编辑器桥接](../../wiki/entities/unity-mcp-ivanmurzak.md)

## 一手资料

- [固定源码或官方 MCP 文档](https://github.com/IvanMurzak/Unity-MCP/tree/7011d639e314d925c5f78a347092b58f443e4759)
- [README](https://github.com/IvanMurzak/Unity-MCP/blob/7011d639e314d925c5f78a347092b58f443e4759/README.md) · [许可证](https://github.com/IvanMurzak/Unity-MCP/blob/7011d639e314d925c5f78a347092b58f443e4759/LICENSE)

## 技术与核验

Unity 2022.3+；CLI Node.js 22.14+。插件主动通过 SignalR 连接共享 GameDev-MCP-Server（固定 9.7.3），Agent 走 stdio 或 Streamable HTTP。Cloud 默认，Custom 可本地无账号。RQL query / mutate / schema 支持筛选与批量修改，1.0.0 起取代许多旧单操作工具。csharp-exec 用 Roslyn，tests-run 支持 EditMode/PlayMode；AiToolType/AiTool 可注册自定义 C# 工具，编译游戏需显式 UNITY_MCP_RUNTIME。

官方 Unity 6000.6.4f1、DeepSeek Flash、20 任务×3 次，对比旧 0.93.4 与 RQL 工具面：均 59/60，平均 prompt token 138272→26013、工具调用 5.5→3.8、耗时 8.8→5.4s；特定场景作者数据，不是当前版本或机器人控制频率。Node 24 TypeScript 构建成功，manifest/port/rql/setup-mcp 四组 78 个原仓测试通过；未启动 Unity、服务和游戏。

## 使用与边界

Installer unitypackage / OpenUPM 或 unity-mcp-cli install-plugin 安装；在 AI Game Dev 选择 Custom，启动并配置客户端。先只读 rql-query 检查场景，审核修改，再截图和运行测试。

默认本地 loopback、auth none 允许同机进程调用；建议 token、隔离与版本控制。Cloud 可能在错误日志包含项目片段。隐藏工具仍可按名调用，不是权限边界。引擎与资产另有许可。编辑器运行不代表机器人动力学正确。
