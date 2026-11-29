# PraisonAI 官方文档 · 本地推理与离线边界

- **类型：** 项目官方文档
- **项目：** <https://praison.ai/docs/introduction/>
- **代码：** <https://github.com/MervinPraison/PraisonAI>
- **核对日期：** 2026-11-29
- **核对范围：** 官方 [Run Fully Offline](https://praison.ai/docs/guides/run-fully-offline/)、[Privacy & Data Handling](https://praison.ai/docs/features/privacy/)、[Local Models](https://praison.ai/docs/features/local-models/) 和 [Offline Testing](https://praison.ai/docs/features/offline-testing/) 中与本地文本推理、依赖、遥测、检索和测试有关的说明；对照官方仓库实现。
- **通读：** 已完成

## 一手资料要点

- 离线示例将 `Agent` 指向本机 Ollama 已下载的模型。软件包、依赖和模型权重需要先准备好；模型服务器若位于局域网另一台主机，属于自托管但仍需局域网。
- 框架遥测默认关闭；显式关闭遥测与禁止 LiteLLM 启动时获取在线价格表是两件事。需要分别设置，并在限制出站的环境验证。
- 生成模型、向量化模型、向量数据库和工具服务分别核对；本地聊天模型并不能证明知识检索或工具也只在本机运行。
- `ScriptedModel` 可提供确定的响应与工具调用，适合无模型环境的流程回归；不衡量本地模型能力。

## 对 wiki 的映射

- [PraisonAI 详情页](../../wiki/entities/praisonai.md)
- [固定版本源码归档](../repos/praisonai.md)
