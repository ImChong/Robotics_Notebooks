# PoolBot 官方代码 / PoolBot Official Repository

- **仓库：** [Alice-in-oven/PoolBot](https://github.com/Alice-in-oven/PoolBot)
- **固定提交：** [`56d3b7aec41f3d1e37160814834f4952be9f54be`](https://github.com/Alice-in-oven/PoolBot/tree/56d3b7aec41f3d1e37160814834f4952be9f54be)
- **核对日期：** 2026-12-03。
- **许可：** [MIT](https://github.com/Alice-in-oven/PoolBot/blob/56d3b7aec41f3d1e37160814834f4952be9f54be/LICENSE)（仓库代码）；论文许可单列。
- **相关归档：** [论文全文](../papers/poolbot_arxiv_2612_01696.md) · [项目页](../sites/poolbot.md)
- **产物：** [留出布局记录](https://github.com/Alice-in-oven/PoolBot/blob/56d3b7aec41f3d1e37160814834f4952be9f54be/results/heldout_racks_512_1023.json)、评测脚本、配置、场景和规划器源码。四批各 128 局，共 405 局清台、99 局丢白球、5 局卡住、3 局摔倒。

## 可运行范围

[`test_rack8.py`](https://github.com/Alice-in-oven/PoolBot/blob/56d3b7aec41f3d1e37160814834f4952be9f54be/poolbot/test_rack8.py) 以运动学替身检查场景执行分支和规划接口，不依赖 Isaac Sim、GPU 或策略权重；官方说明需要 NumPy、PyTorch。[`eval_heldout.sh`](https://github.com/Alice-in-oven/PoolBot/blob/56d3b7aec41f3d1e37160814834f4952be9f54be/scripts/eval_heldout.sh) 先跑 CPU 测试，再在 Isaac Lab 环境调用 `run_rack8.py`，使用留出起始布局 512、640、768、896。完整评测必须有 `walker.pt`、`striker.pt`、`legs_base.pt`；README 明确三项权重和训练代码尚未公开。
