# RoboHarness-RL 官方仓库

- **类型：** GitHub 仓库
- **代码：** <https://github.com/aim-uofa/RoboHarness-RL>
- **核查版本：** [ad7e1dd](https://github.com/aim-uofa/RoboHarness-RL/tree/ad7e1ddad944be8c638bd0715b7edb4e919bde3e)，2026-12-01 核对。
- **许可证：** 仓库 Apache-2.0；第三方依赖单独授权。[RoboTwin 权重](https://huggingface.co/RoboHarness-RL/RoboHarness-RL-Qwen3.5-9B-RoboTwin) 和 [LIBERO-Pro 权重](https://huggingface.co/RoboHarness-RL/RoboHarness-RL-Qwen3.5-9B-LIBERO-Pro) 模型卡均标 Apache-2.0，各列四个 safetensors 分片。
- **论文：** [arXiv:2611.32016](https://arxiv.org/abs/2611.32016)；[归档](../papers/roboharness_rl_arxiv_2611_32016.md)
- **项目页：** <https://aim-uofa.github.io/RoboHarness-RL/>；[归档](../sites/roboharness-rl.md)

## 代码入口和核验

- `python -m liteharness` 进入 `liteharness/cli.py`，分派到 `liteharness/orchestrator/cli.py`。协调器 `orchestrator/launch/coordinator.py` 绑定环境、工具和策略会话；`orchestrator/episode/episode_loop.py` 执行动作并记录回执、发布新观测。
- 原生策略分支通过 `liteharness/agent/native/tool_loop.py` 的 `NativeTurnLoop.run` 投影上下文、向 provider 请求，并处理配对的工具结果。评测用 `roboharness_rl.eval.make_jobs` 产出任务表，再由 `scripts/evaluate.sh` 调度；RL 见 `scripts/train_rl.sh` 与 `docs/training.md`。
- 实际运行官方 `python -m liteharness run --env synthetic --task synthetic_pick_place --provider scripted --max-steps 5`，返回 `state: completed; official_success: null`。这是合成脚本 CPU 冒烟，不是 RoboTwin、LIBERO-Pro 或真实 VLM 的成绩。
