# Ultralytics MCP Server 官方文档核读

- **类型：** site / hosted MCP service
- **项目页：** <https://www.ultralytics.com/zh/mcp>
- **用户提供短链：** <https://bit.ly/49zXppV>（2026-12-31 实际跳转至官方中文页，HTTP 200）
- **技术文档：** <https://docs.ultralytics.com/platform/mcp>
- **固定文档版本：** [mcp.md @ 9fa9f7ad](https://github.com/ultralytics/ultralytics/blob/9fa9f7ada06770066c24d7179f48df2e6079f462/docs/en/platform/mcp.md)
- **官方发布文章：** [Sergiu Waxmann，2026-12-07](https://www.ultralytics.com/blog/mcp-server-claude-ultralytics)
- **服务地址：** <https://platform.ultralytics.com/mcp>
- **API 契约：** <https://platform.ultralytics.com/openapi.json>（2026-12-31，v0.2.28，SHA256 f640bc94e049a9f90a8bb52913f8cfb2a4157d595e9a63bbebb363700874081d）
- **公开客户端配置与技能：** [ultralytics/skills](https://github.com/ultralytics/skills)，见[仓库归档](../repos/ultralytics-mcp-client.md)
- **核对范围：** 通读中文项目页正文、12 月 7 日官方博客正文及固定提交的完整 MCP 技术文档（连接、权限、工具、隐私、限制和故障排查）；取回公共 OpenAPI 契约并核对关键信息与 HTTP 端点。未登录、未调用实际账号工具；服务端实现未公开确认。
- **通读：** 已完成
- **沉淀到 wiki：** [Ultralytics MCP](../../wiki/entities/ultralytics-mcp.md)

## 核对结论

- MCP 通过 Streamable HTTP 和 OAuth 提供有权限约束的 Platform 任务编排，不是新的视觉网络或本地控制程序。官方说明工具从同一 OpenAPI 契约生成，按 SDK resource_operation 命名；秘密字段及需秘密的操作被排除。公开 REST 契约含 72 路径、102 HTTP 操作，不能当作已验证的 MCP 工具数量。
- 典型流程：查工作区和数据集、导入图像、按类别自动产生候选标注、人工审查、估算训练成本、启动云训练、轮询状态、导出模型或创建托管端点。工具提交与实际完成分离。
- View 必选；Create and edit、Train and deploy、Delete 可选。训练、部署、收费标注或托管推理使用工作区余额，自动充值可能动用绑定付款方式；估价不扣额度，账单随实际 GPU 时间变化。断开连接后下次调用拒绝；团队角色仍约束权限。
- 图像预测接受公开 URL 或 base64；本地文件通过 Platform 或 REST API 上传。共享账户 API 限流，纯浏览器且无后端的应用不支持。独立端点与本地导出可供生产应用另行调用。
- 官方技能仓公开，不证明托管服务实现可自托管；本次未见服务端源码、端到端训练/部署时延基准或机器人硬件测试。

## 对 wiki 的映射

- [Ultralytics YOLO](../../wiki/entities/ultralytics.md) — 模型训练、推理、导出的本地工程入口。
- [Agent 工具调用接口](../../wiki/methods/agent-tool-use-interface.md) — 授权、契约与异步结果核验。
