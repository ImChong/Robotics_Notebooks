# PyRUA-Coder 1.0：公开评测 harness 与托管 27B API

- **类型：** 官方代码/发布说明
- **核对快照：** [Coder 分支 `362ed7e4421d0d3941fb07cf1d731a6f77c00a85`](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/362ed7e4421d0d3941fb07cf1d731a6f77c00a85)
- **核对日期：** 2026-12-12
- **通读：** 已完成
- **核对范围：** 固定版本 README 与 LIBERO 评测调用路径。未访问登录区或发 API 请求。

[官方 README](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/362ed7e4421d0d3941fb07cf1d731a6f77c00a85/README.md)宣布以 Apache-2.0 公开推理与评测 harness，并提供托管 27B 模型 API；许可证条目不代表模型权重开放。训练代码和数据、论文真机工作站与 FP8 服务栈都不随发布提供。

[评测入口](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/362ed7e4421d0d3941fb07cf1d731a6f77c00a85/eval/run.py)为每个 LIBERO 任务和种子启动 [play 模块](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/362ed7e4421d0d3941fb07cf1d731a6f77c00a85/src/pyrualean/play.py)，后者组装机体说明和 Robot API，交给 [openai_runtime](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/362ed7e4421d0d3941fb07cf1d731a6f77c00a85/src/pyrualean/openai_runtime.py)完成模型交互；仿真与所需 SAM3 服务位于本地。评测记录区分预算内通过环境判定与智能体按协议自报完成。服务回包中的排队与推理耗时有别于客户端估算的网络耗时。托管路径要上传回合图像；论文中的本地模型耗时不能直接当作 API 的端到端轮次时延。
