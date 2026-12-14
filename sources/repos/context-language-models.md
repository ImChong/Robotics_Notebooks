# Context Language Models 官方实现

- **仓库：** [facebookresearch/context-language-models](https://github.com/facebookresearch/context-language-models)
- **核对范围：** 固定 46608f8d40b64eae1589c3f1f460f9a8f44f9029。通读 README 和 pyproject.toml 的 CLI 定义，并结合实体页已核对的 ClmAgent、ContextEnv 与消息协调调用。本文路径为 Harbor 最小运行入口。未执行评测。
- **通读：** 已完成
- **论文：** [arXiv:2609.37725](https://arxiv.org/abs/2609.37725)

## 工程入口

- pyproject.toml 把 clm-harbor 映射到 clm_harness.cli:main；README 使用 clm-minimal 运行 Harbor 任务。
- ContextBench 的任务生成仓独立于 CLM。主仓的 suffix_cache_reuse 子目录提供 SGLang 与 vLLM 集成说明。

## 对 wiki 的映射

- [Context Language Models](../../wiki/entities/paper-context-language-models.md)
