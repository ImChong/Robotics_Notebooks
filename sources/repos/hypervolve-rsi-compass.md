# RSI-Compass 官方仓库与榜单

- **代码：** <https://github.com/hypervolve-ai/rsi-compass>；仓库 Apache-2.0；外部资产使用各自的许可与访问条件。
- **核查提交：** [2657c0e](https://github.com/hypervolve-ai/rsi-compass/tree/2657c0e29f7960323659443ca6980afc3d9b9a36)。
- **榜单：** <https://hypervolve-ai.github.io/rsi-compass/>
- **对应节点：** [RSI-Compass](../../wiki/entities/paper-rsi-compass.md)。

按固定源码核对 `leaderboard/cli.py`：validate 路径读取注册表和成绩条目，校验已登记的 Harbor 任务定义并构造榜单快照；render 路径重新加载输入、组装快照后输出报告。此处只核对榜单链路，没有运行任务、训练、评测或模型。
