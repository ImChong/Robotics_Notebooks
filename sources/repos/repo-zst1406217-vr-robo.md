# zst1406217/VR-Robo：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zst1406217/VR-Robo
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`vrrobo_isaaclab/README.md`、`vrrobo_renderer/README.md`、`vrrobo_isaaclab/scripts/rsl_rl/train_gs.py`、`play_gs.py`、`vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/wrapper/gs_env_wrapper.py`、`vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/tasks/vrrobo/mdp/observations.py`、`vrrobo_renderer/render_server.py`、`vrrobo_renderer/gaussian_renderer/__init__.py`（pinned commit `0d519b534158b5abff9246bd3f35a2747f926576`）。
- **通读：** 已完成
- **核对的提交：** `0d519b534158b5abff9246bd3f35a2747f926576`
- **README：** https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/README.md
- **维护方短描述：** [RA-L 2025] VR-Robo: A Real-to-Sim-to-Real Framework for Visual Robot Navigation and Locomotion
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库为 RA-L 2025 论文 *VR-Robo: A Real-to-Sim-to-Real Framework for Visual Robot Navigation and Locomotion*（`arXiv:2502.01536`）的官方代码库，采用 MIT 协议（`vrrobo_renderer/` 沿用 Inria 3DGS 非商业研究条款声明）。项目以双进程双环境架构耦合 3D Gaussian Splatting 真实场景重建渲染与 Isaac Lab（v1.3.0）四足机器人（Unitree Go2）强化学习训练：独立渲染端 `vrrobo_renderer/render_server.py`（Python 3.8）通过 RPyC（端口 18861）接收相机与动态锥桶位姿，调用 `diff-plane-rasterization` 实时渲染 320×180 视图并经 TCP Socket（端口 12345）回传；Isaac Lab 端（Python 3.10）在 `gs_image_feature` 观测项中执行域随机化并用预训练 `timm` `vit_tiny_patch16_224` 提取视觉特征，经 `RslRlGSEnvWrapper` 接入内置 `rsl_rl` `OnPolicyRunner` 运行 `train_gs.py` / `play_gs.py`（随仓附带 `model_7400.pt` 与 `low_level_policy/model.pt`）。
- [README.md](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/README.md)
- [vrrobo_renderer/render_server.py](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_renderer/render_server.py)
- [vrrobo_isaaclab/scripts/rsl_rl/train_gs.py](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_isaaclab/scripts/rsl_rl/train_gs.py)
- [vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/tasks/vrrobo/mdp/observations.py](https://github.com/zst1406217/VR-Robo/blob/0d519b534158b5abff9246bd3f35a2747f926576/vrrobo_isaaclab/exts/vrrobo_isaaclab/vrrobo_isaaclab/tasks/vrrobo/mdp/observations.py)
