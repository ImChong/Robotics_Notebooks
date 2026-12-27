# RUA-R1 官方复现双仓

- **论文：** https://arxiv.org/abs/2612.41437v1
- **项目主页：** https://rua-r1.github.io/
- **代码：** [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) · [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1)
- **固定快照：** [RLinf d45c347e](https://github.com/RLinf/RLinf/tree/d45c347e64c23febb91e6d3eb2de691830ae704f) · [RPent d24dc943](https://github.com/RLinf/RPent/tree/d24dc9436b0fabf9da43eaa8e64d0a40086e55f8)
- **配套权重：** https://huggingface.co/RLinf/RUA-R1
- **核对日期：** 2026-12-27
- **核对范围：** RLinf 分支 README、训练 Hydra 启动入口、阶段二 YAML、runner/agent loop 核心调用；RPent `robots/rl/README.md`、工具协议调用、rollout 与发布目录、真机/评测入口。未运行分布式仿真集群或硬件。
- **通读：** 已完成上述复现路径的相关实现，未逐文件审计整个两个上游平台。

| 工程路径 | 核对结果 |
| --- | --- |
| RLinf `examples/agent/rpent/prepare_tasks.py` | 任务生成入口；详细说明在同目录 README |
| `examples/agent/rpent/train.py` | Hydra 读配置，构造 tokenizer 与 mixed_simulators/mixed_training_dataset、Cluster/placement，启动 rollout、RPentAgentLoopWorker、MAMegatronActor、RolloutBufferWorker；`RPentAsyncGRPORunner.run()` 开始异步训练 |
| `rlinf/agents/rpent/agent_loop.py` | `_run_episode` 打开会话、采样 `_sample_turn`，工具解析、执行结果进入下一轮，最后关闭会话 |
| `examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage2_7env_rua_r1_128gpu.yaml` | 7 池 endpoint、每池 group 配额、`max_ready_buffer_factor: 1.3`、difficulty_sampler enabled 及 mastered_weight 0.15 |
| RPent `robots/rl/deploy/serve.py` | 多节点仿真池 supervisor 和 YAML；router 由 `robots.rl.pool.server router` 启动 |
| RPent `robots/rl/protocol/sim_client.py` | `SimPoolClient` 的 `/sessions/open`、`/execute`、`/execute_batch`、finish、close HTTP 接口 |
| RPent `robots/rl/eval/rollout/rollout.py` | `open_session`、模型请求、`execute_batch`、`finalize_episode`/`close_session`；九套评测 manifest 和脚本在 `robots/rl/eval`，真机入口 `robots/rl/real_robot/run_real_franka.py`、`run_real_arx.py` |

运行顺序：先启动 RPent 仿真与 SAM 3 服务，准备数据，再运行 RLinf 的 4B 两步验证或 27B Stage1→Stage2 的 128 RL GPU 配置；阶段二接阶段一 checkpoint。README 不是模型运行成功证明。真实机器人四平台演示中，公开仓库可核实 Franka/ARX 入口，YAM 不应默认具有独立可运行适配器。两个分支发布为训练/评测复现快照，其他主线程序仍可继续迭代。两仓 LICENSE 为 Apache-2.0。

## 小型本地验收及评测边界

- 直接调用固定 RPent `protocol/validation.py` 的纯标准库 `validate_relations`：合法 box/深度高度范围通过，反向 box 与错误 z_range 均抛 ValueError（3/3 合成样例）。这验证字段关系，不验证物理动作。
- 实测读取 `robots/rl/eval/benchmarks/tier1/manifest.json`，9 个公开 benchmark 合计 2,465 条记录、2,464 条 valid（RoboTwin 250 计划、249 有效）。阶段二 YAML 的最小/最大组配额总和分别 66/168，夹住 128 组更新预算。
- 公开 manifest 特别写明 LIBERO 评测为 seeds 40–44，和新版 0–39 训练切分不重叠，但旧阶段 1/2 legacy 池在所见 suite 中含 0–49。论文附录 B 也写 0–49。故主表普通 LIBERO 不宜当作严格未见初始状态；LIBERO-PRO 扰动和 RoboUniverse 未见仿真器有独立口径。未重新训练、验证所有数据哈希或跑 GPU。

- [论文归档](../papers/rua-r1-arxiv-2612-41437.md) · [项目页](../sites/rua-r1.md) · [模型卡](../models/rua-r1.md) · [详情](../../wiki/entities/paper-rua-r1.md)
