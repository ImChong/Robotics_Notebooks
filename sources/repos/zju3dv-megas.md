# zju3dv/MeGAS：热力耦合仿真和回放源码

- **官方仓库：** <https://github.com/zju3dv/MeGAS>
- **核对快照：** [`9ef47db5433ff2482c6bc4f21b243d8934002506`](https://github.com/zju3dv/MeGAS/tree/9ef47db5433ff2482c6bc4f21b243d8934002506)；2026-12-07 核对公开 `HEAD`、README 和入口脚本。
- **发布：** 作者 README 的 2026-10-08 新闻列出模拟代码及交互回放器；2026-10-30 宣布可在其 PhysStudio 体验。仓库原始 MeGAS 代码 Apache-2.0，PhysGaussian、Warp-MPM 等第三方组件各遵原许可。
- **安装声明：** [README](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/README.md)报告 PyTorch 2.0、CUDA 12.4、NVIDIA Warp 1.7.2、RTX 4070 Ti（12 GB），安装入口 `bash run_install.sh`。不是本次基准或最低配置承诺。

| 入口 | 源码行为 |
|---|---|
| [`scripts/1_run_candy_house.sh`](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/scripts/1_run_candy_house.sh) | 指定糖果屋、jelly/foam、球形边界及其配置；输入预对齐 PLY |
| [`gs_simulation.py`](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/gs_simulation.py) | 添加内部粒子，构造 MPM_Simulator，配置热源；每 10 步保存 `gs_render/` 中的 PNG 与 `deform_XXXX.pt` |
| [`gs_simulation_gui.py`](https://github.com/zju3dv/MeGAS/blob/9ef47db5433ff2482c6bc4f21b243d8934002506/gs_simulation_gui.py) | `--mpm_path` 读取模拟结果，`GaussianSplattingGUI(opt).render()` 提供视角、播放和温度可视化，可选静态背景高斯；不应用于真实温度反演 |

默认输出：`log/gaussians/candy_house/mpm/solid-jelly_liquid-foam_thermal-sphere/test/@<timestamp>/`。此路径是预对齐资产的可运行模拟与离线回放，不自动重建现场或复刻全部论文实验。本站仅静态检查，无 GPU 运行记录。

对应：[MeGAS 知识详情](../../wiki/entities/paper-megas-2606-23455.md)。
