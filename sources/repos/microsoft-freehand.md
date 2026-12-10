# microsoft/FreeHand：公开运行时核对

- **代码：** [官方仓库](https://github.com/microsoft/FreeHand) · [ee2e106](https://github.com/microsoft/FreeHand/tree/ee2e106f0b998cc4c8ed27fa0615e4aa757686af)
- **许可：** MIT（根目录 LICENSE）。发行名为 `freehand-ai`。
- **核对范围：** README、项目配置、`cli.py`、`runtime/agent.py`、会话和计量相关入口；未运行模型、没有执行智能体生成的命令。
- **通读：** 已完成

`pyproject.toml` 将命令映射到 `freehand.cli:main`。无界面模式进入 `ui.run_headless`，实际循环位于 `Agent.run_turn`：读入有效上下文、调用模型并记用量、验证返回的工具参数、经本地进程获得输出、重新载入有效的对话编辑，再附状态计量并持久化。没有工具调用且不是被输出上限截断的回答才正常结束。当前发行含额外配置，例如可选上下文压缩与工具集成，不能把论文的干净基线视为每一种发行配置。
