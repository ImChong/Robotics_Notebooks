# ZainZh/RESET 官方仿真复现

- **仓库：** https://github.com/ZainZh/RESET
- **核对快照：** [9bd8165fde6e893628a24ec4c824e1dc966d7380](https://github.com/ZainZh/RESET/tree/9bd8165fde6e893628a24ec4c824e1dc966d7380)，2026-12-08。
- **开放内容：** 4 本体 × 8 任务的 32 个冻结策略、MuJoCo 世界、受信 runner、只读评分器和 TEST 布局。未提供 Rebuild/Examine/Self-improve 的完整流水线、原始示范或真机栈。仓库 MIT，第三方资产另有许可；SAM3 权重需按上游访问条件单独取得。
- **运行入口：** `eval.py --robot franka --task stack_cups --layouts test`，Franka runner 批量启动单回合子进程，载入场景和冻结控制器，执行后由隔离评分器裁决并输出结果。xTrainer、LIFT2 与 G1 使用各自 runner。
- **验证：** CPU 执行 `eval.py --help` 与 `--table`；验证种子解析、论文 4 × 8 参考表结构及临时结果聚合。表格模式不运行 MuJoCo，也没有复测成功率。
- **映射：** [项目归档](../sites/reset-2611-31894.md) · [论文归档](../papers/reset-arxiv-2611-31894.md) · [知识详情](../../wiki/entities/paper-reset-2611-31894.md)。
