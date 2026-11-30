# Poke & Wiggle · 论文复现实验代码

- **类型：** 官方公开实验代码
- **代码：** <https://github.com/pokeandwiggle/papers-public>
- **轨迹：** <https://huggingface.co/datasets/pokeandwiggle/ai-scientist-trajectories>
- **核对范围：** 查阅默认分支的实验代码索引，锁定 DSD 分支提交 `9181f45e3520cf6889523e0e68d34a9d36549a41`；比对三个 Florence 预设，查阅 `train/__main__.py`、`inference/serve.py` 和 `inference/validate.py` 入口并验证 Python 语法。未安装训练依赖、运行模型或连接真机。
- **通读：** 已完成

默认分支是实验索引，代码分布在各论文分支。DSD 分支的 `florence_bin_q01` 明确选用 1/99 分位，`florence_bin` 使用较宽分位，`florence_dsd` 切换到方向–尺度表示。这些代码支持核对方法及对照的动作契约，不包含 Poker 后端与真机工位的完整服务。推理示例不提供认证，不能把它当作可直接暴露在公网的服务。

- [官方原文章节](../blogs/paw-agent-native-cern.md)
- [第 2 章知识节点](../../wiki/entities/paw-agent-native-cern.md)
