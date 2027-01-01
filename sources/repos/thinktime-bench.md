# Vincent-Leon/ThinkTime-Bench 官方实现

- **类型：** repo
- **链接：** https://github.com/Vincent-Leon/ThinkTime-Bench
- **固定版本：** https://github.com/Vincent-Leon/ThinkTime-Bench/tree/f78d65e965b4b9cfa7a6a1c8d96711440167132d
- **核对范围：** 完整README及四份docs，CLI `exp/thinktime.py`、`realtime_env.py` 时钟核心、`run_dual_shared_episode.py` 计时封装与分支档案、`token_profiles.json`、skills/scoring关键入口；未通读全部实验代码，未安装第三方仿真或调用外部模型。
- **通读：** 未完成

公开CLI的默认wall运行、60配置、3种子、默认jev/text/advice三策略生成540回合；可选择think/plan，300s/40技能、连续3失败阻断、done复核。run→run_jobs→run_dual_shared_episode，模型决策与主线程仿真分离；RealtimeSim调用门控、token_delay、clock_end/wait控制冻结和交付。快/慢分支独立速率，TOKEN_SCALE将a乘k、P/D除k。旧CLI token默认L20 a=.145,P=2821,D=23.6，不可直接等同论文H20每模型档案；参考H20需要指定底层脚本档案配置。技能执行器读真值、抓放等物理动作，部分抽屉/格柜技能使用运动学抽象。verify检查记录内lag阈值，并不证明无遗漏回合（仅遍历已有目录）；pack输出episode/timeline/manifest校验和。

CPU实测：官方CLI --dry-run 540条计划；11个自写断言（任务数、去重、分类、计划数；lag边界3个；抽取原函数token_delay 4个，共11）全部通过。未启动模型/仿真；不声称复现论文分数。原始实验输出和模型权重未打包，依赖RoboCerebraBench数据、第三方实现及OpenAI兼容服务。仓库树没有LICENSE，复用授权需核实。README中文历史研发数字与现论文区分。
