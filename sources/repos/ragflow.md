# RAGFlow v1.0.0 | Infiniflow 官方代码与文档

- **维护方：** Infiniflow 与 RAGFlow 开源社区。
- **原文：** [v1.0.0 发布说明](https://github.com/infiniflow/ragflow/releases/tag/v1.0.0) · [固定提交 db1cd59](https://github.com/infiniflow/ragflow/tree/db1cd5929a7885a3074547791f5ecc4d2f891739) · [官方快速入门](https://ragflow.io/docs) · [1.0.0 混合检索配置](https://ragflow.io/docs/v1.0.0/search_settings)。
- **核对范围：** 2026-12-04，稳定版发布说明与 README、快速入门的解析/检索/引用链路，以及固定版本的普通聊天检索和回答后处理；未将截图中可变的 main、Stars 或桌面提交计为稳定版功能。
- **通读：** 已完成

源码根许可 Apache-2.0，依赖和外部模型遵循各自许可。官方部署流程提供 Docker Compose 和源码方式；开源 1.0.0 的 DeepDoc 布局分析、OCR、表格识别走 CPU。测试前仍需确定检索后端、模型服务与文档格式；未安装服务或运行真实文档/生成模型。

## 固定实现定位

- [普通聊天管线](https://github.com/infiniflow/ragflow/blob/db1cd5929a7885a3074547791f5ecc4d2f891739/internal/service/chat_pipeline.go)：`AsyncChat` 组织模型、检索和证据上下文；配置知识参数且有嵌入模型时调用 `Retrieval`。引用启用时调用回答装饰逻辑，不是模型对每条事实的自动认证。
- [检索测试文档](https://github.com/infiniflow/ragflow/blob/db1cd5929a7885a3074547791f5ecc4d2f891739/docs/guides/dataset/retrieval_testing.md)：先看命中片段与顺序，区分索引和生成问题。
