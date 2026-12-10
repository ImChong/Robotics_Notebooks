# Tian-Nian/control_your_robot：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Tian-Nian/control_your_robot
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`README_CN.md`、`LICENSE`、`pyproject.toml`、`requirements.txt`、`eval_offline.sh`、`example/collect/collect.py`、`src/robot/controller/controller.py`、`scripts/client.py` 与 `third_party/agilex-arm-gravity-compensation/main.py`。
- **通读：** 已完成
- **核对的提交：** `0a101d1931e1b68f639b0657302b5fe60ffaf76d`
- **README：** https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/README.md
- **维护方短描述：** this project provide a verity of code help you collect data from your robotic arm, have fun!
- **文档段落：** 入门指引
- **核对结论：** 该仓库是一个面向具身智能数据采集与 VLA 策略真机部署的 Python 机械臂控制工程框架（`pyproject.toml` 要求 Python >= 3.10），以抽象控制器基类 `Controller`（`src/robot/controller/controller.py`）和机器人组装层 `my_robot/` 统一适配松灵 Piper、睿尔曼 Realman、Franka、UR、Y1 及 Tracer/Bunker 移动底盘等多种硬件。主线工作流支持通过 `example/collect/collect.py` 或主从遥操作采集原始 HDF5 数据，经 Xspark 格式转换并补全语言指令后接入 `XPolicyLab` 训练，再经 `my_robot/replay_robot.py` 离线回放或 `example/deploy/real_env_client.py` / `scripts/client.py` 与策略服务端联动部署（另在 `feat/shm-runtime` 分支维护共享内存运行时）。仓库采用 Apache-2.0 协议；本次仅完成静态源码与配置核对，未连接真实机械臂/相机硬件运行采集或部署验证。
- [pyproject.toml](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/pyproject.toml)
- [src/robot/controller/controller.py](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/src/robot/controller/controller.py)
- [example/collect/collect.py](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/example/collect/collect.py)
- [scripts/client.py](https://github.com/Tian-Nian/control_your_robot/blob/0a101d1931e1b68f639b0657302b5fe60ffaf76d/scripts/client.py)
