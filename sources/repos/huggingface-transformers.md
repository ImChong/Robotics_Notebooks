# Hugging Face Transformers

- **来源：** [官方源码仓库](https://github.com/huggingface/transformers) · [v5.26.0 发布记录](https://github.com/huggingface/transformers/releases/tag/v5.26.0) · [固定源码快照](https://github.com/huggingface/transformers/tree/29794f6f32e02c53c7ef47e0435fe51e5dd569cb)
- **机构：** 拥抱脸（Hugging Face）
- **版本：** v5.26.0，2026-12-04 发布；提交 `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`。
- **许可：** [框架代码 Apache-2.0](https://github.com/huggingface/transformers/blob/v5.26.0/LICENSE)；Hub 模型、数据及第三方依赖另行核对。
- **核对范围：** 固定版本 README、LICENSE、文档概览、Quickstart、Trainer API 简介和图文生成指南；核对 AutoModel 内置类映射、Pipeline 单样本调用、文本生成 Pipeline 与 GenerationMixin 的生成入口。范围不包括所有模型、后端和训练策略实现。
- **通读：** 已完成

| 一手资料 | 对应证据 |
|---|---|
| [概览](https://github.com/huggingface/transformers/blob/v5.26.0/docs/source/en/index.md) · [Quickstart](https://github.com/huggingface/transformers/blob/v5.26.0/docs/source/en/quicktour.md) | 区分配置、模型定义、任务头和预处理；对照推理与 Trainer 的入口 |
| [Trainer](https://github.com/huggingface/transformers/blob/v5.26.0/docs/source/en/main_classes/trainer.md) · [图文生成](https://github.com/huggingface/transformers/blob/v5.26.0/docs/source/en/tasks/image_text_to_text.md) | 训练循环、collator、训练参数；图文 processor 组织聊天模板和图像张量 |
| [AutoModel 映射](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/auto/auto_factory.py) | 载入配置后按 Auto 类的映射选取具体实现，由其加载权重 |
| [Pipeline 基类](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/pipelines/base.py) · [文本生成实现](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/pipelines/text_generation.py) · [生成循环](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/generation/utils.py) | 文本／聊天预处理，设备放置与推理上下文、`generate` 和结果后处理 |

[对应知识节点](../../wiki/entities/huggingface-transformers.md)。源码核验不等于已安装、加载检查点、跑训练、测延迟或部署机器人。
