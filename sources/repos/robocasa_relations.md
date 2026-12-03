# RoboCasa-Relations 基准源码 / RoboCasa-Relations Benchmark Code

- **代码：** [relate2act/robocasa_relations](https://github.com/relate2act/robocasa_relations/tree/1cdfb06d4fd6becb42bb71ae8c67a96a209bb621)，MIT，核查于 2026-12-03。
- **关联资料：** [项目与数据](../sites/relate2act.md) · [论文](../papers/relate2act_arxiv_2612_02433.md)
- **范围：** 脚本专家示范、LeRobot v3 写入、重放及策略评测；README 的重放策略用于验证评测协议。论文策略源码与权重未从该仓库核实。
- **版本约束：** README 固定 RoboSuite 5ce6643f、RoboCasa 4f8a298、MuJoCo 3.3.1、LeRobot 0.4.4，厨房资产需另装；脚本收集需要 OMPL，重放和评测不需要此扩展。
- **评测入口：** [trial_evaluation.py](https://github.com/relate2act/robocasa_relations/blob/1cdfb06d4fd6becb42bb71ae8c67a96a209bb621/src/robocasa_relations/trial_evaluation.py) 读取划分试验 JSONL、恢复场景，调用策略 reset/act 并逐步检查任务关系，写逐试验数据及 summary.json。已静态核对代码，未运行模拟器。
