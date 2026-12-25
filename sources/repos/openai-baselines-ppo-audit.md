# OpenAI Baselines PPO2 原始实现核对

- **仓库：** https://github.com/openai/baselines
- **核对日期：** 2026-12-25
- **核对范围：** 公开接口读取 `baselines/ppo2/ppo2.py`（blob d307e9bc86cb4f2add624c096477e82512fda382）、`model.py`（3d56bc9011665156a245d797f02b2c17bc75ff85）、`runner.py`（5a30505fd622494df6e3facf4c02c4fa8c90eaf0）完整核心函数。检查 rollout、GAE、旧负 log probability、概率比、value clip、Adam、advantage 标准化；未运行原实验。
- **通读：** 已完成
- **源论文：** [PPO](../papers/ppo_reading_arxiv_1707_06347.md)
- **对应节点：** [PPO 论文](../../wiki/entities/paper-proximal-policy-optimization.md)

代码 `Runner.run` 采样后计算返回，`learn` 在 `noptepochs` 内循环并 shuffle，`Model.train` 调用实际 TF 优化；value clipping 属实现附加选择。
