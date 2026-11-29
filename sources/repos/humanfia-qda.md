# humanfia/qda｜QDA 官方实现

- **类型：** 官方源码与运行文档
- **链接：** [humanfia/qda](https://github.com/humanfia/qda)
- **修订：** [dc39a02bfd87bb2790e34001708d54ce9131e076](https://github.com/humanfia/qda/tree/dc39a02bfd87bb2790e34001708d54ce9131e076)
- **许可：** 仓库 Apache-2.0；各模型以各自卡片为准，GLM 模型卡标注 MIT。
- **项目页：** [MIT HAN Lab](https://mit-han-lab.github.io/qda-blog/) · [项目页归档](../sites/qda-han-lab.md)
- **论文：** [arXiv:2611.23388v1](https://arxiv.org/abs/2611.23388v1) · [论文核读](../papers/qda-arxiv-2611-23388.md)
- **权重：** [qda-lab](https://huggingface.co/qda-lab)
- **核对范围：** README、搜索/格式/发布文档，静态追踪 `qda-agent`、`qda build`、`kl`、`gencheck`、`handin` 和 `qda eval` 的入口与模块；未运行 GPU 搜索。
- **通读：** 已完成

| 入口 | 在源码中核实的作用 |
|---|---|
| `qda-agent prepare` | `qda_agent.prepare` 准备模型、语料和校准输入，调用 `qda-kl ref` 生成搜索及 holdout 参考缓存，建立 candidate 0 和 `search.yaml`。 |
| `qda-agent search` | `qda_agent.cli.search` 报告 doctor 检查并转到 run，由 `flow.py` 与 `judge.host` 托管 agent 和预算。 |
| `qda build` / `kl` | `judge/commands.py` 将构建请求入队，量化 CLI 经 `BuildConfig.build()` 输出 checkpoint；评分取冻结副本并提交 score 任务，`qda_kl.score` 在服务引擎计算。 |
| `gencheck` / `handin` | 管理长生成抽查和按优先级提交候选，后者冻结快照并可入队做兼容性检查。 |
| `qda eval RUN_DIR` | `qda_kl.eval.rundir` 对胜出候选与 candidate 0 计算留出 KL；不等同于跑完论文各终测套件。 |

公开搜索文档指出默认隔离为 `none`，任务可动到发起账户能写的文件；不得把论文的隔离设定当作开箱默认。官方小模型起点为 [quickstart](https://github.com/humanfia/qda/blob/dc39a02bfd87bb2790e34001708d54ce9131e076/docs/quickstart.md) 的 Qwen3-0.6B W4A16 构建。
