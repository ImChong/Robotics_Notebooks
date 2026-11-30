# LangSmith（产品页 + 文档 + 控制台）

> 来源归档（步骤 2.5 商业产品核查，2026-09-29）

- **标题：** LangSmith
- **类型：** site
- **营销页：** <https://www.langchain.com/langsmith>
- **文档：** <https://docs.langchain.com/langsmith/home>
- **控制台：** <https://smith.langchain.com/>
- **入库日期：** 2026-09-29
- **关联 OSS：** LangChain / LangGraph / Deep Agents（**可不开 LangSmith 运行**）
- **一句话说明：** LangChain 公司的 **agent evals、可观测性、调试与部署** 平台；LangGraph 文档中的 trace/visualization 与 production deployment 叙事强依赖此产品层。

## 开源边界

| 类别 | 状态 |
|------|------|
| 公开文档 | 可读 |
| smith.langchain.com 托管 | **商业 SaaS**；需注册/密钥 |
| 自托管替代 | 非本页范围；工程上可用 OpenTelemetry 等自建 trace |

## 对 wiki 的映射

- [`wiki/entities/langsmith.md`](../../wiki/entities/langsmith.md)


## 2026-11-30 平台复核

- **原文：** [LangSmith Platform](https://www.langchain.com/langsmith-platform)
- **通读：** 已完成

产品页覆盖观测、运行与治理，不依赖单一框架。平台功能与各个开源项目和客户端的许可证分别核对；Agent Lake 是 LangChain 对轨迹存储与分析闭环的设计概括。
