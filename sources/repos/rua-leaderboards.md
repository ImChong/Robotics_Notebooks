# RUA Leaderboards：逐样本机器人使用智能体榜单仓库

- **原始链接：** <https://github.com/Littleor/RUA-Leaderboards>
- **项目页：** <https://leaderboard.ieai.cc/>
- **入库日期：** 2026-12-29
- **固定源码：** [043a582e2423024e46cd400d07c3b8bde63745de](https://github.com/Littleor/RUA-Leaderboards/tree/043a582e2423024e46cd400d07c3b8bde63745de)
- **许可证：** 仓库根 LICENSE 为 Apache-2.0；仿真资产及各提交数据按各自许可，RoboLab 资产多数 CC BY-NC-SA 4.0。
- **核对范围：** 通读 README、通用 SUBMIT.md 和四套独立提交指南（LIBERO / RoboDojo / RoboLab-120 / RoboDojo Real-time），阅读完整 check.py、两个 recorder.py、realtime.py 的数据读取、校验、状态录制与时钟路径；核对四目录 tasks.csv、逐样本 CSV 和实时 agents.json、官方站点四分榜页面。没有递归通读所有参赛模型论文或执行模型、仿真回合与 3D 渲染。
- **通读：** 已完成
- **代码：** <https://github.com/Littleor/RUA-Leaderboards>
- **引用论文（非榜单独立论文）：** [TurboRUA，arXiv:2612.21840](https://arxiv.org/abs/2612.21840)。榜单是该工作同期发布的工具，不将其冒充为论文的全部方法。
- **开放边界：** 逐样本 CSV、任务与代理元数据、提交检查器、状态录制器、实时包装器和少量示例轨迹公开；完整回放由网站和相应提交的 Hugging Face 数据集承载。主仓未提供站点前端实现或各模型完整评测环境。
- **运行入口：** [check.py](https://github.com/Littleor/RUA-Leaderboards/blob/043a582e2423024e46cd400d07c3b8bde63745de/check.py)；[Realtime](https://github.com/Littleor/RUA-Leaderboards/blob/043a582e2423024e46cd400d07c3b8bde63745de/submission/robodojo-realtime/realtime.py)。
- **验证记录：** 本地 Python + NumPy 2.3.5 复算 25 份结果 CSV，逐份确认样本数与唯一性、二值结果；LIBERO SPAR 1978/2000、Native-RUA 1895/2000，配对计数 (双方成功1878，仅前者100，仅后者17，均失败5)；RoboDojo Native 983/2100，RoboLab PyRUA 771/1200，RoboDojo Real-time Native 93/250、SPAR 1/250。9 个时间到控制步边界例与两个官方函数一致；模拟环境对象下 Realtime 包装器的 7 项断言验证等待推进、旧命令保持和动作计数分离。直接运行检查器对每套 2 样本示例均返回 NOT READY（预期的全量提交要求，缺 1998/2098/1198 个样本；RoboLab preview 额外 runs_per_task=1 而非10）；LIBERO/RoboDojo 已有两行 trace/状态通过结构检查；RoboLab 示例两条 trace/状态单独校验均无错误，不把 preview 当全量提交。不是策略复现或仿真成功率独立复现。

对应详情：[RUA Leaderboard](../../wiki/entities/rua-leaderboards.md)；[网站核对记录](../sites/rua-leaderboards.md)。
