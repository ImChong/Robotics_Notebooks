# Beam Bots 核心仓库

- **作者：** James Harton；官方仓库组织 beam-bots。
- **原始链接：** <https://github.com/beam-bots/bb>
- **官网：** <https://beambots.dev/>
- **作者发布文：** <https://harton.nz/blog/announcing-beam-bots/>
- **许可证：** Apache-2.0（核心仓库）
- **固定修订：** `12303b49aa5ade9c3ab0cf9e2c50c13974268b40`；该修订的 `mix.exs` 声明 0.38.1，不等同于核实最新 Hex 发布。
- **入库日期：** 2026-12-15
- **通读：** 已完成
- **核对范围：** 官方 README、入口与监督树、命令生命周期、路径消息分发、撤防回调与拓扑退出分支；静态阅读，未运行。

## 源码坐标

- [机器人根监督器](https://github.com/beam-bots/bb/blob/12303b49aa5ade9c3ab0cf9e2c50c13974268b40/lib/bb/supervisor.ex)：根为 `:rest_for_one`，拓扑为 transient 子进程；耗尽预算后保留根和安全控制器，而不是无休止重启硬件。
- [命令运行时](https://github.com/beam-bots/bb/blob/12303b49aa5ade9c3ab0cf9e2c50c13974268b40/lib/bb/robot/runtime.ex)：按机器人模块注册运行时、启动临时命令进程并监控退出。
- [路径消息分发](https://github.com/beam-bots/bb/blob/12303b49aa5ade9c3ab0cf9e2c50c13974268b40/lib/bb/pub_sub.ex)；[安全控制器](https://github.com/beam-bots/bb/blob/12303b49aa5ade9c3ab0cf9e2c50c13974268b40/lib/bb/safety/controller.ex)：登记的撤防回调与进程生命周期分离；拓扑不可用时无法重新使能。
- [SO-101 集成](https://github.com/beam-bots/bb_so101)属配套仓库，本次只收录用户指定的框架节点。
- [Wiki 节点](../../wiki/entities/beam-bots.md)
