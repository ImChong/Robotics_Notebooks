---
type: entity
project_id: openviking-context-database
project: https://openviking.ai/
code: https://github.com/volcengine/OpenViking
tags:
  - llm-agents
  - agent-memory
  - context-database
  - agent-infrastructure
status: complete
updated: 2026-12-12
related:
  - ./hermes-agent.md
  - ./agent-reach.md
  - ../concepts/agentic-coding-software-fundamentals.md
sources:
  - ../../sources/repos/last500-20261212-0078-openviking-context-database.md
  - ../../sources/repos/volcengine-openviking.md
  - ../../sources/sites/openviking-ai.md
summary: "OpenViking 是火山引擎 Viking 团队开源的 AI Agent 上下文数据库：以 viking:// 虚拟文件系统统一组织知识资源、跨会话记忆和技能，通过目录浏览、分层摘要与范围检索按需提供上下文。"
original: ../../sources/repos/last500-20261212-0078-openviking-context-database.md
---

# OpenViking 上下文数据库

OpenViking 是面向 AI Agent 的开源上下文数据库，将知识资源、用户记忆和技能统一组织为可浏览、可检索的 viking:// 虚拟文件系统。

## 一句话定义

OpenViking 用目录结构给智能体的记忆、知识和技能定义可搜索范围。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RAG | Retrieval-Augmented Generation | 结合检索结果补充生成上下文；OpenViking 将检索范围组织到目录层级 |
| URI | Uniform Resource Identifier | viking:// 地址用于定位上下文目录或资源 |
| LLM | Large Language Model | 语言模型代理从上下文库按需读取信息 |
| AGPL | GNU Affero General Public License | OpenViking 仓库采用的开源许可证 |

## 为什么重要（对机器人研究与工程）

机器人研发 Agent 会跨论文、代码仓库、实验记录和技能说明工作。OpenViking 提供一种把这些上下文作为可检查目录管理的工程方案：Agent 可先查看项目或目录摘要，再按需读取原始内容，并将会话中的经验整理为后续任务可复用的记忆。

它是 Agent 上下文基础设施，不是运动策略或机器人控制框架。可作为机器人科研与编码 Agent 的上下文存储选型候选，具体适配性仍取决于数据接入、权限隔离和部署方式。

## 核心原理

OpenViking 将内容映射到统一的 viking:// 命名空间。README 展示的基本分区包括：

- **resources**：项目文档、仓库、网页等外部或共享资料。
- **user/{user_id}/memories**：从交互中积累的偏好和经验。
- **user/{user_id}/resources**：用户自己的项目资料。
- **user/{user_id}/skills**：代理可复用的任务技能。
- **sessions**：可归档和检查的会话内容。

它把传统上不可见的向量索引包装成文件式操作：代理可以列目录、查看树、读取或搜索条目。目录摘要支持三层渐进式读取：

| 层级 | 内容 | 使用方式 |
|------|------|----------|
| L0 | Abstract，一句话摘要 | 快速筛选相关目录 |
| L1 | Overview，结构和要点概览 | 判断是否值得继续深入 |
| L2 | 原始详情 | 只在任务需要时读取完整内容 |

检索可限定在某个项目或记忆子目录内，避免每次都在一个扁平集合中搜索。会话提交后可归档对话并抽取记忆；官方文档还介绍了将来源材料编译为 wiki、知识图谱或报告的流程。

## 工程实践

| 项目 | 说明 |
|------|------|
| 资料组织 | 为机器人项目、论文、仿真环境和实验日志规划稳定目录，再把数据接入资源树 |
| 检索策略 | 先按目录缩小范围，再依据任务读取摘要、概览或原文 |
| 记忆维护 | 将跨会话偏好和执行经验作为可检查内容管理，定期核对抽取结果 |
| 集成边界 | 评估 Agent harness、权限模型、部署形态和数据生命周期；按官方文档验证具体接口 |
| 许可证 | AGPL-3.0；集成到服务或产品前应评估许可证义务 |

本仓库归档的资料不足以证明其对机器人工作负载的检索质量、延迟或可靠性优于其他方案；应基于目标数据与任务自行评测。

## 局限与风险

- **不是机器人专用系统。** 现有项目定位是通用 AI Agent 上下文数据库，机器人任务所需的时序、坐标系、传感器同步等语义仍需上层建模。
- **分层摘要有信息损失。** L0/L1 适合筛选和规划，关键实验参数与安全约束应回到 L2 原文核实。
- **记忆抽取需要审查。** 自动归纳可能遗漏上下文或固化错误经验；重要实验结论应保留原始记录并可追溯。
- **许可证需要评估。** 仓库采用 AGPL-3.0，商用集成前需结合部署方式咨询合规意见。

## 源码运行时序图

入口：`openviking-server`（先 `openviking-server init` 生成 `~/.openviking/ov.conf`；`pyproject.toml` 中 `openviking-server = openviking_cli.server_bootstrap:main`）。下图为服务启动与一次 `POST /resources` 添加资源的路径；不含 `ov` Rust CLI 内部与 `ingest_resource_request` 内部实现。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户终端
    participant SB as openviking_cli/server_bootstrap.py main()
    participant BS as openviking/server/bootstrap.py _main()
    participant APP as openviking/server/app.py create_app（FastAPI）
    participant SVC as OpenVikingService（service/core.py）
    participant C as HTTP 客户端（ov CLI 或 SDK）
    participant RT as routers/resources.py add_resource
    participant ING as ingest_resource_request
    U->>SB: openviking-server [--host] [--port] [--config] [--with-bot]
    SB->>SB: 预解析 --config，分流 init / doctor / ingest 子命令
    SB->>BS: bootstrap.main()，进入 _main()
    BS->>BS: 解析参数与 ov.conf，run_startup_health_check_or_exit
    BS->>BS: _abort_if_port_in_use
    BS->>APP: create_app(config, host, port, workers, with_bot)
    alt workers 大于 1
        BS->>APP: uvicorn.run（多进程）
    else 单进程
        BS->>APP: _run_restartable_server → uvicorn.Server.run
    end
    Note over APP,SVC: lifespan 启动阶段
    APP->>SVC: lifespan 内创建 OpenVikingService()，set_service
    APP->>APP: 注册中间件（请求 ID、观测、异常处理）与各 router（含 resources、search、sessions）
    C->>APP: POST /resources
    APP->>RT: add_resource(request, ctx)
    RT->>SVC: get_service()，取 service.resources
    RT->>ING: ingest_resource_request(request, ctx, resources=service.resources, config, wait)
    ING-->>RT: 执行结果
    RT-->>C: response_from_result
```

图依据：volcengine/OpenViking@0b713a5，读过 `README.md`（安装与启动命令）、`pyproject.toml`（scripts 入口）、`openviking_cli/server_bootstrap.py`（main 分流）、`openviking/server/bootstrap.py`（_main 片段：健康检查、端口、create_app、uvicorn 分支）、`openviking/server/app.py`（lifespan 与路由注册片段）、`openviking/server/routers/resources.py`（add_resource）、`openviking/service/core.py`（类定义与 initialize 位置，仅看到部分）。

## 关联页面

- [Hermes Agent](./hermes-agent.md) — 常驻 Agent 运行时，也包含持久记忆机制；可比较运行时内建记忆与独立上下文数据库。
- [Agent Reach](./agent-reach.md) — 提供外部资料读取和检索渠道，可与 OpenViking 的长期上下文组织互补。
- [Agentic Coding 软件工程基础](../concepts/agentic-coding-software-fundamentals.md) — 研发 Agent 的工程环境与上下文管理实践。
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — 面向人类策展的持久知识编译方式。

- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：对照工具契约、执行与反馈。
- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解任务分解、行动与反馈。

## 参考来源

- [一手原文核对](../../sources/repos/last500-20261212-0078-openviking-context-database.md)：README 将本地自托管 AGPLv3 服务与另行启用许可的企业发行分开；目录范围可帮助限定检索，但多租户访问控制仍需单独配置。

- [OpenViking 仓库源归档（本站）](../../sources/repos/volcengine-openviking.md)
- [OpenViking 官方项目页归档（本站）](../../sources/sites/openviking-ai.md)
- [volcengine/OpenViking（GitHub）](https://github.com/volcengine/OpenViking)
- [OpenViking 官方文档：Architecture](https://docs.openviking.ai/en/concepts/01-architecture)
- [OpenViking 官方文档：Context Layers](https://docs.openviking.ai/en/concepts/03-context-layers)
- [OpenViking 官方文档：Retrieval](https://docs.openviking.ai/en/concepts/07-retrieval)
- 源码核对（2026-11-02）：volcengine/OpenViking@0b713a5，读过 README.md、pyproject.toml、openviking_cli/server_bootstrap.py、openviking/server/bootstrap.py、openviking/server/app.py、openviking/server/routers/resources.py、openviking/service/core.py；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [OpenViking README](https://github.com/volcengine/OpenViking/blob/main/README.md) — 目录模型、上下文类型与快速开始
- [OpenViking 官方文档](https://docs.openviking.ai/) — 架构、检索、会话与集成说明
