# tud-amr/m3p2i-aip：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/tud-amr/m3p2i-aip
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `0745c7b161d946526a6401ca2dcb5f8a3b745902` 下的 `README.md`、`pyproject.toml`、`thirdparty/README.md`、`scripts/reactive_tamp.py`、`scripts/sim.py`、`src/m3p2i_aip/planners/motion_planner/m3p2i.py` 与 `examples/`（`example_aip_panda.py`、`example_aip_parallel.py`、`example_key.py`）。
- **通读：** 已完成
- **核对的提交：** `0745c7b161d946526a6401ca2dcb5f8a3b745902`
- **README：** https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/README.md
- **维护方短描述：** Code for the IEEE Robotics and Automation Letters paper titled "Multi-Modal MPPI and Active Inference for Reactive Task and Motion
- **核对结论：** 该仓库为 IEEE RA-L 2024 论文《Multi-Modal MPPI and Active Inference for Reactive Task and Motion Planning》的官方开源代码（MIT 许可），结合主动推理（Active Inference）符号任务规划与基于 GPU 并行仿真采样（Isaac Gym）的多模态模型预测路径积分（M3P2I）运动规划。运行时采用双进程 ZeroRPC（`tcp://127.0.0.1:4242`）架构：服务端 `scripts/reactive_tamp.py` 启动多环境无头 `IsaacGymWrapper` 执行并行 rollout 与 `M3P2I` 优化（计算推/拉双模态权重 `weights_1`/`weights_2` 并自适应调节逆温度 `beta`），客户端 `scripts/sim.py` 运行单环境可视化仿真并同步状态与执行动作。项目强依赖手工从 NVIDIA 官网下载的 Isaac Gym Preview 4（Python 3.8 + `torch==1.13.1`）；本次核对为静态代码检查，未安装 Isaac Gym 或运行交互式 TAMP 仿真。
- [README.md](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/README.md)
- [scripts/reactive_tamp.py](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/scripts/reactive_tamp.py)
- [scripts/sim.py](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/scripts/sim.py)
- [src/m3p2i_aip/planners/motion_planner/m3p2i.py](https://github.com/tud-amr/m3p2i-aip/blob/0745c7b161d946526a6401ca2dcb5f8a3b745902/src/m3p2i_aip/planners/motion_planner/m3p2i.py)
