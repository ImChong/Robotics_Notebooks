# GamRef MCP：游戏界面设计参考服务

- **类型：** 托管服务（开源未确认）
- **项目页：** <https://gamref.com/mcp>
- **作者/维护者：** GamRef 服务方
- **版本与许可：** 托管 Pro 服务；源码及 OSS 许可未确认
- **核验日期：** 2026-12-28
- **核对范围：** 官网首页、MCP 说明、guides 索引、llms-zh.txt、llms-full.txt、定价、服务条款和隐私政策公开正文；未登录、订阅、读取账号内素材或调用授权 MCP；GitHub 网页及 API 均 404，源码和许可无法核实。
- **通读：** 已完成
- **知识节点：** [GamRef MCP：游戏界面设计参考服务](../../wiki/entities/gamref-mcp.md)

## 一手资料

- [固定源码或官方 MCP 文档](https://gamref.com/mcp)
- [工具说明](https://gamref.com/llms-full.txt) · [中文说明](https://gamref.com/llms-zh.txt) · [定价](https://gamref.com/pricing) · [服务条款](https://gamref.com/terms) · [隐私政策](https://gamref.com/privacy)

## 技术与核验

公开文档给出 https://gamref.com/api/mcp，Streamable HTTP + OAuth。一般 get_pattern_summary 取得跨游戏模式，再 find_patterns/list_game_screens 选案例、get_screen_spec 获取结构、按需 get_screen_image；game_style/reusable_components/game_flow 支持跨页一致性。官方称 10 万+ 游戏界面，为厂方自报；工具名来自公开文档而非实际 tools/list 或源码。

公开网页及技术说明 HTTP 200；用户提供仓库 https://github.com/itsjcole/gamref 网页/API 均 404，git clone 无法访问，无法区分私有或删除。MCP 页称 60 次/分钟、1500 次/天；llms-zh.txt 为 30 次/分钟、1000 次/天，文档冲突，实际额度以账号服务为准。未调用付费 MCP，未测延迟或验证库规模。

## 使用与边界

官网 /mcp 要求 Pro 后选择客户端并完成 OAuth，不是免费注册即可调用 remote MCP。网页浏览可免费，官方 OAuth 路线无需自行申请 API key。可作仿真交互界面或 HMI 设计参考。

条款限制复制、批量下载、重售及特定训练用途；第三方游戏截图和素材权利并不因 MCP 返回而转让。付费生成消耗 Credits。不可将 API 可调用等同开源、免费或可自托管。
