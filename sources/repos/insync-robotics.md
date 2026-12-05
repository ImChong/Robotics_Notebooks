# InSync 作者实现 / Official InSync implementation

- **代码：** https://github.com/InSync-robotics/InSync
- **固定版本：** [86bd980f89ad73e7619d829e1c7c6e61280e6f56](https://github.com/InSync-robotics/InSync/tree/86bd980f89ad73e7619d829e1c7c6e61280e6f56)，Apache-2.0；第三方依赖、权重和数据各有条款。
- **项目：** https://insync-robotics.github.io/
- **论文：** https://arxiv.org/abs/2612.04415v1
- **权重：** [EB-ALFRED Qwen](https://huggingface.co/insync-robotics/ebalfred-qwen35-insync) · [EB-ALFRED Gemma](https://huggingface.co/insync-robotics/ebalfred-gemma4-e4b-insync) · [RoboLab π₀.₅ 训练](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-pi05) · [RoboLab Cosmos3 训练](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-cosmos3)
- **数据：** [EB-ALFRED](https://huggingface.co/datasets/insync-robotics/ebalfred-insync-data)，仓库说明列出 19,819 条 SFT 记录与 3,618 个 RL 起始状态；[RoboLab-120 Cosmos3 轨迹](https://huggingface.co/datasets/insync-robotics/robolab120-insync-cosmos3-traces) 独立分发。
- **核对范围：** 根目录及三套仿真入口 README，RoboLab 的训练文档、`agent_loop.py`、`pool.py`、`reward.py`、`score_v5.py` 与 `common/judge_v5.py`。未实跑模拟器、模型或真机。
- **通读：** 已完成

RoboLab 发布训练/评估脚本，训练环境使用 Isaac Sim 5.0 / Isaac Lab 2.2 及区别于 EmbodiedBench 的 verl 补丁。一次规划轮执行 π₀.₅ 的 10×15 或 Cosmos3 的 5×32 控制步。评估脚本可在 rollout 后用同一规则计算不一致率，这不代表验证器在推理中参与控制。RoboLab 代码的奖励还包含部分完成度、单轮错误封顶和格式罚项，不能用论文概览的二值任务奖励直接复现。

- [论文归档](../papers/insync_arxiv_2612_04415v1.md) · [作者项目站归档](../sites/insync-robotics.md)
