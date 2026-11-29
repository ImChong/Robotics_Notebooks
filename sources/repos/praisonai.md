# PraisonAI 官方代码仓库

- **类型：** 项目官方源码
- **项目：** <https://praison.ai/docs/introduction/>
- **代码：** <https://github.com/MervinPraison/PraisonAI>
- **作者：** Mervin Praison 与项目贡献者
- **许可证：** MIT（仓库根目录 LICENSE；外部模型与依赖另查许可）
- **源码版本：** [c015eed7ca122a49fcec672e18cd7b09d88e499f](https://github.com/MervinPraison/PraisonAI/tree/c015eed7ca122a49fcec672e18cd7b09d88e499f)，该提交中 Python 核心包声明版本为 1.8.4
- **核对范围：** 通读该版本仓库 README 的核心包、快速上手、完全离线和架构分层说明，阅读 ARCHITECTURE.md 的 Python 包分层、运行时和遥测说明；结合核心包的 Agent 初始化、同步执行与聊天、LLM 适配与遥测配置源码核对本文的离线路径。
- **通读：** 已完成

## 源码导航

- [架构说明](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/ARCHITECTURE.md)；[核心包声明](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/pyproject.toml)。
- [Agent 初始化](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/praisonaiagents/agent/agent.py)；[同步入口](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/praisonaiagents/agent/execution_mixin.py#L849)；[ChatMixin](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/praisonaiagents/agent/chat_mixin.py#L2314)。
- [LLM 与 LiteLLM 调用](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/praisonaiagents/llm/llm.py#L1995)；[OllamaAdapter](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/praisonaiagents/llm/adapters/__init__.py#L437)；[遥测配置](https://github.com/MervinPraison/PraisonAI/blob/c015eed7ca122a49fcec672e18cd7b09d88e499f/src/praisonai-agents/praisonaiagents/_config.py#L29)。
- 运行时走可选的 `llm` 依赖。仓库的机器人场景应用是本知识库提出的用法，不是上游提供的控制器或真机结果。

## 对 wiki 的映射

- [PraisonAI 详情页](../../wiki/entities/praisonai.md)
- [官方文档归档](../sites/praisonai.md)
