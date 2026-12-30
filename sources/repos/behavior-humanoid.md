# BEHAVIOR Humanoid 开源实现

- **链接：** <https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid>
- **版本：** Benchmark a6194c71ee307c2c95dd7ec40e9ed85dc57859b6；Policy 61d717e477fb02316b1a0912fe12bf3c15982fa8；BHDDL git submodule 79dca1d3f2feb3dfd291e1a0cc7c2af3f86186d9
- **核对日期：** 2026-12-30
- **核对范围：** 三仓 README、Benchmark NOTICE、目录树及子模块，env/physics/rollout、指标、policy schema、infer 和 BHDDL 有序条件/成功计时相关实现；未安装完整环境或下载集/模型。
- **通读：** 已完成

| 阶段 | 入口 |
|---|---|
| 仿真与采集 | `./bh` 菜单安装并下载资产；PICO 遥操作，`./bh inspect` / `./bh validate --all` |
| 任务 | [BHDDL](https://github.com/Behavior-Humanoid/BHDDL) 的 catalog、condition_evaluation.Sequence、TaskEvaluator，`problem0.bhddl`；初态/目标校验可不加载资产 |
| 训练 | [Policy 仓](https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy) 的 `bhp-train`，LeRobot v3.0，单任务或场景目录 |
| 评估 | `bhp-infer --policy <policy> --checkpoint <dir> --activity <task> --out <dir> --n-tries 20`，`policy_eval_sync.run_trial`；按记录 FPS 调度，50 Hz |
| 状态/动作 | `state_103_to_policy_48` 与 `split_policy_action` 检查有限数值和宽度；schema 的 80D 区间 0:64、64:71、71:78、78:80 |
| 物理及成功 | PhysicsExecutor dt=0.001、decimation=20；TaskEvaluator 默认 goal hold 100 tick，可覆盖；Sequence 有序粘滞阶段。崩溃单独统计，不能把缺失回合自动当成功 |

三个仓库的 README 声明 MIT，第三方授权独立，SONIC ONNX、G1、Lightwheel 资产另行分发；NVIDIA Isaac Sim EULA。独立运行原始 schema 和 metrics 纯 CPU 函数的 5 项断言：48/80 宽度、80D 区间、78D 无颈兼容、79D 拒绝、可变长度阶段 eligible 聚合。未运行 MuJoCo、Isaac Sim、ONNX 或 GPU 训练，未验证完整数据/权重。

- [wiki 节点](../../wiki/entities/paper-behavior-humanoid.md)
