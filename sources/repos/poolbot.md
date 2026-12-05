# PoolBot 官方代码 / PoolBot Official Repository

- **仓库：** [Alice-in-oven/PoolBot](https://github.com/Alice-in-oven/PoolBot)
- **固定提交：** [`3304f6880504e5b3c6db6a0c18b749951e193755`](https://github.com/Alice-in-oven/PoolBot/tree/3304f6880504e5b3c6db6a0c18b749951e193755)
- **核对日期：** 2026-12-05。
- **许可：** [MIT](https://github.com/Alice-in-oven/PoolBot/blob/3304f6880504e5b3c6db6a0c18b749951e193755/LICENSE)（仓库代码）；论文许可单列。
- **相关归档：** [论文全文](../papers/poolbot_arxiv_2612_01696.md) · [项目页](../sites/poolbot.md)
- **产物：** [留出布局记录](https://github.com/Alice-in-oven/PoolBot/blob/3304f6880504e5b3c6db6a0c18b749951e193755/results/heldout_games_512_1023.json)、评测脚本、配置、场景和规划器源码。四批各 128 局，共 405 局清台、99 局丢白球、5 局卡住、3 局摔倒。

## 当前发布与复现入口

- 仓库提供 [`scripts/train.py`](https://github.com/Alice-in-oven/PoolBot/blob/3304f6880504e5b3c6db6a0c18b749951e193755/scripts/train.py)、起始状态采集与 [`scripts/play.py`](https://github.com/Alice-in-oven/PoolBot/blob/3304f6880504e5b3c6db6a0c18b749951e193755/scripts/play.py)。训练由三个步行阶段（目标、绕桌、杆尖间隙）和两个击球阶段（残差、接触横向运动惩罚）组成。
- [Hugging Face 官方权重归档固定版本](https://huggingface.co/whatever2003/PoolBot/tree/43bad13af749b310ebec77c9922f268ecbc81a9d) 的 API 标记公开、非 gated、MIT；列出整局行走 `walker_nav_margin.pt`、击球时下肢控制 `walker_nav.pt`、击球残差 `striker.pt` 及两份 `start_states_*.pt`。后两份用于单杆训练和评测，不是整局驱动的三个策略之一。本次核验文件清单，未加载权重。
- 官方环境为 Linux、Python 3.10、Isaac Sim 4.5.0 与 Isaac Lab 2.1.1（`90b79bb`），需要 NVIDIA GPU。把三个策略放入 `checkpoints/` 后，用 `python scripts/play.py --first-game 512 --out outputs/games_512 --headless` 跑第一组；另外三组首号为 640、768、896。默认每组 128 局，官方报告 RTX 4090 每组约两小时。脚本写 `result.json`、`shots.json`，记录环境有轨迹时写 `trajectory.npz`。未复跑仿真或真机。
