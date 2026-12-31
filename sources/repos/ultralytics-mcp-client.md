# Ultralytics MCP 客户端配置与 Agent Skills

- **类型：** repo（客户端配置、技能说明，非托管 MCP server 源码）
- **组织：** Ultralytics
- **链接：** <https://github.com/ultralytics/skills>
- **版本：** [b4ec4c7da391644f57aab2e741bc6aac6307f13a](https://github.com/ultralytics/skills/tree/b4ec4c7da391644f57aab2e741bc6aac6307f13a)，连接插件 manifest 0.1.2
- **许可：** 仓库 LICENSE AGPL-3.0，README 提及 Enterprise 选项；托管服务条款与权重许可另查。
- **项目页：** <https://www.ultralytics.com/zh/mcp> · [官方文档归档](../sites/ultralytics-mcp.md)
- **核对范围：** 完整 README、plugins/yolo/README.md、plugins/ultralytics/mcp.json、.codex-plugin/plugin.json、连接器 SKILL.md、许可证类型及 CI 中技能/manifest 校验脚本；针对 MCP 入口和仓库开放范围静态核对，未通读每个 YOLO 模型族技能参考手册，也未执行远程调用。
- **通读：** 已完成

## 实现证据

- [plugins/ultralytics/mcp.json](https://github.com/ultralytics/skills/blob/b4ec4c7da391644f57aab2e741bc6aac6307f13a/plugins/ultralytics/mcp.json)：URL 与 OAuth 授权/令牌端点、CIMD 客户端配置。
- [插件 manifest](https://github.com/ultralytics/skills/blob/b4ec4c7da391644f57aab2e741bc6aac6307f13a/plugins/ultralytics/.codex-plugin/plugin.json)：加载 MCP 配置和技能；列举评审用例，不是实测结果。
- [连接器 SKILL.md](https://github.com/ultralytics/skills/blob/b4ec4c7da391644f57aab2e741bc6aac6307f13a/plugins/ultralytics/skills/ultralytics/SKILL.md)：账户定位、读取后操作、从返回 ID 轮询、删除联动影响；区分显示名称、slug 与数据库 ID。
- plugins/yolo 包含八个独立的学习/工作说明（模型、数据、训练、调参、推理、导出、CLI 与总览），本身没有 hook、MCP 或可执行脚本；它指导 Agent 使用真正的 Python/CLI 工具。
- 本地执行官方 .github/workflows/ci.yml 中 Validate skills and manifests 的 Python 静态检查：8 个技能、8 个 OpenAI metadata、5 个 manifests 验证通过。不是托管 MCP 集成测试。
- 公开 API 契约可核对端点和方法；可能过滤不适合 MCP 的 API 操作，不能证明授权账户可见工具的全集。未访问私有账户、未开始标注、训练、部署或消费额度。

## 对 wiki 的映射

- [Ultralytics MCP](../../wiki/entities/ultralytics-mcp.md)
