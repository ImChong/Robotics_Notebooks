# yang-zj1026/legged-loco：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/yang-zj1026/legged-loco
- **入库日期：** 2026-12-10
- **核对范围：** 已通读该提交的 `README.md`、`LICENSE`、`isaaclab_exts/omni.isaac.leggedloco/setup.py`、`rsl_rl/setup.py`、`rsl_rl/pyproject.toml`、`scripts/cli_args.py`、`scripts/train.py`、`scripts/demo_matterport.py` 与 `scripts/run_data_collection.py`。
- **通读：** 已完成
- **核对的提交：** `87b0d3d18404e784abc0a62227bc41c940f29ecc`
- **README：** https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/README.md
- **维护方短描述：** Low-level locomotion policy training in Isaac Lab
- **文档段落：** 入门指引
- **核对结论：** 该仓库为面向 Isaac Lab（基于 `yang-zj1026/IsaacLab` 分支与 Isaac Sim 4.1.0）的足式机器人底层运动与视觉导航策略训练框架，目录树覆盖 Unitree `go1`、`go2`、`h1` 与 `g1` 的基础及视觉配置（`*_low_base_cfg.py`、`*_low_vision_cfg.py`）。架构由三部分构成：一是以扩展包形式软链接进 Isaac Lab 的 `isaaclab_exts/omni.isaac.leggedloco`（含 MDP 动作、多层级指令生成器、`objnav_rewards.py` 与观测历史包装器 `RslRlVecEnvHistoryWrapper`）；二是内嵌并扩展的 `rsl_rl` v2.0.2（增加 `ActorCriticDepthCNN`、`ActorCriticHistory` 等模块）；三是 `scripts/` 下的训练、Matterport 场景策略回放及 VLN-CE 数据采集调度脚本。仓库根目录采用 MIT 许可，内嵌 `rsl_rl` 保留 ETH Zurich / NVIDIA 的 BSD-3-Clause 声明。

## 核对的源码与文档入口

- [scripts/train.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/train.py)
- [scripts/cli_args.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/cli_args.py)
- [scripts/demo_matterport.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/demo_matterport.py)
- [scripts/run_data_collection.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/scripts/run_data_collection.py)
- [isaaclab_exts/omni.isaac.leggedloco/setup.py](https://github.com/yang-zj1026/legged-loco/blob/87b0d3d18404e784abc0a62227bc41c940f29ecc/isaaclab_exts/omni.isaac.leggedloco/setup.py)
