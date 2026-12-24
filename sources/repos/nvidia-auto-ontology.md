# NVIDIA Auto Ontology 官方源码与运行文档

- **官方仓库：** https://github.com/NVIDIA/auto-ontology
- **机构：** 英伟达（NVIDIA）
- **版本：** main @ [70e75e5b3ea1ee206a9c6e32518574e14f301016](https://github.com/NVIDIA/auto-ontology/tree/70e75e5b3ea1ee206a9c6e32518574e14f301016)，后端与 MCP 包在该提交的版本均为 1.5.0（非声称已安装发行包）。
- **核对日期：** 2026-12-24
- **许可：** Apache-2.0；模型端点、数据库、外部服务以及第三方依赖另行遵循其条款。
- **核对范围：** 完整公开 README、DEPLOYMENT、architecture、connections、authentication、conversation-api、MCP 主文档及 MCP README、OpenAPI 说明；官方技术博客全文另见 [发布文章](../blogs/nvidia-auto-ontology-2026-12-17.md)。静态核对 Compose、两个包的 pyproject、环境配置、连接注册表、ingestion 入口、semantic compile 与逐表处理、ReAct agent/pipeline/loop/retrieve/run_sql/submit/config、connector routing、FastAPI chat 路由、Next.js chat gateway、MCP main/server/tools/chat/readiness 及三个技能说明的相关契约。已获取完整仓库；不宣称逐行审查全部 1,611 个跟踪文件、所有驱动与前端组件。
- **通读：** 已完成

## 原始入口

以下路径固定在上述提交，避免移动主分支造成接口混淆。

- [README](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/README.md)、[architecture](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/architecture.md)、[connections](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/connections.md)
- [Compose](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docker-compose.yml)、[Kubernetes 部署](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/DEPLOYMENT.md)、[模型配置](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/.env.example)
- [MCP](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/mcp.md)、[REST/SSE](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/conversation-api.md)、[认证](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/authentication.md)、[OpenAPI](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/docs/openapi/auto-ontology-api.json)
- [连接注册](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/auto_ontology/connectors/registry.py)、[ingest](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/auto_ontology/ingestion_service/ingest.py)、[compile](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/auto_ontology/semantic/compile.py)、[逐表处理](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/auto_ontology/semantic/visit_enter.py)
- [MCP 服务入口](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/mcp/auto_ontology_mcp/__main__.py)、[工具集合](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/mcp/auto_ontology_mcp/tools.py)、[chat](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/mcp/auto_ontology_mcp/chat.py)
- [网关 route.ts](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/frontend/app/api/chat/completions/route.ts)、[后端 chat](https://github.com/NVIDIA/auto-ontology/blob/70e75e5b3ea1ee206a9c6e32518574e14f301016/auto_ontology/server/chat/router.py)、[ReAct 实现目录](https://github.com/NVIDIA/auto-ontology/tree/70e75e5b3ea1ee206a9c6e32518574e14f301016/auto_ontology/retrieval/text_to_sql/react)
- [三个 Agent Skills](https://github.com/NVIDIA/auto-ontology/tree/70e75e5b3ea1ee206a9c6e32518574e14f301016/skills)、[独立评测代码归档](nvidia-auto-ontology-eval.md)、[Apache Ossie](https://ossie.apache.org/)。

## 关键实现核对

- 目录抽取、增量 embedding 与语义编译是不同阶段；后者要显式开启。Term、ColumnAttribute、SqlAttribute、semantic FK 落在 PostgreSQL；pgvector 用于检索。
- README 列 13 种来源；当前注册表 15 个 URL scheme 对应 14 个不重复 connector class（postgres 与 postgresql 同类），新增通用 ODBC 属于可选驱动，并非所有引擎验证通过。
- MCP 1.5.0 是单独 HTTP 服务：6 个允许列出的 GET 路由 + 手写 ask_question/check_readiness。公开 OpenAPI 两份 JSON 一致，当前实际有 127 个 GET/POST/PUT/PATCH/DELETE operation（文档写的 87 已落后），不意味着都对 MCP 公开。
- 本次静态扫描 603 个 backend/MCP Python 文件 AST 均可解析；抽出原始 AST 的 MCP 结果解析和 SSE 解码函数使用本地合成输入验证：105 行载荷返回 100 行、row_count=105、truncated=true；step 事件正常解码，[DONE] 无事件。不是 HTTP/MCP 集成或真实数据库查询；未安装 Docker、未连接模型服务、未跑真实编译/榜单。
- [知识节点](../../wiki/entities/nvidia-auto-ontology.md)
