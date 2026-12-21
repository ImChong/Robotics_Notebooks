# Link-U OS · 智元灵渠 OS Alpha 官方代码

- **机构：** 智元机器人（AGIBOT）
- **链接：** <https://github.com/Link-U-OS/Link-U-OS>
- **通读：** 已完成
- **核对范围：** 主仓中文 README 和六篇中文快速开始文档（索引、环境、构建、部署、操作、FAQ），训练与部署仓中文 README 主文；核对三个根 LICENSE、主仓 Git 子模块清单、训练 ONNX 导出、部署 C++/Python 观测处理、控制配置和仿真入口。源码为核心路径静态核对，不是逐行审计所有依赖或运行结果。
- **核对日期：** 2026-12-21
- **主节点：** [Link-U OS](../../wiki/entities/agibot-link-u-os.md)

| 仓库 | 核对固定提交 | 源文档与实现 |
| --- | --- | --- |
| Link-U-OS | [`64ac7b08`](https://github.com/Link-U-OS/Link-U-OS/tree/64ac7b08dd609dfb463310945856419be470315a) | [中文 README](https://github.com/Link-U-OS/Link-U-OS/blob/64ac7b08dd609dfb463310945856419be470315a/README.zh_CN.md)、[完整快速开始目录](https://github.com/Link-U-OS/Link-U-OS/tree/64ac7b08dd609dfb463310945856419be470315a/document/cn)、[子模块列表](https://github.com/Link-U-OS/Link-U-OS/blob/64ac7b08dd609dfb463310945856419be470315a/.gitmodules) |
| rl_training | [`8bf8fd8b`](https://github.com/Link-U-OS/rl_training/tree/8bf8fd8bbcc38d09731d1b15f894ce7388b08c3d) | [中文 README](https://github.com/Link-U-OS/rl_training/blob/8bf8fd8bbcc38d09731d1b15f894ce7388b08c3d/README.zh_CN.md)、[`export_onnx_dh.py`](https://github.com/Link-U-OS/rl_training/blob/8bf8fd8bbcc38d09731d1b15f894ce7388b08c3d/humanoid/scripts/export_onnx_dh.py) |
| rl_deploy | [`2f6f2f4d`](https://github.com/Link-U-OS/rl_deploy/tree/2f6f2f4d2a7058e527e15882fa32539baafa13a5) | [中文 README](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/README.zh_CN.md)、[`baseline.yaml`](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/rl_controllers/config/baseline.yaml)、[`AcController.cpp`](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/rl_controllers/src/AcController.cpp)、[`rl_deploy_basic.py`](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/aimrl_sdk/examples/rl_deploy_basic.py) |

- 根 LICENSE：三仓均为 Mulan PSL v2。主仓的子模块 pin 为 `rl_training@cbfdf2da`、`rl_deploy@ea036cc2`；表中的组件提交用于本次静态复核，不是递归构建清单。
- [仿真脚本](https://github.com/Link-U-OS/rl_deploy/blob/2f6f2f4d2a7058e527e15882fa32539baafa13a5/deploy/deploy_assets/scripts/start_rl_control_sim.sh)通过 AimRT iceoryx 配置启动 `rl_control_real.launch.py`，launch 的默认控制配置为 baseline。公开仓树包含其 `policy/A2/model.onnx`；没有验证模型执行与真机性能。
