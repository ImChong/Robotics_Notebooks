# MarkFzp/act-plus-plus：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MarkFzp/act-plus-plus
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`constants.py`、`compress_data.py`、`imitate_episodes.py`、`policy.py`、`sim_env.py`（pinned commit `26bab0789d05b7496bacef04f5c6b2541a4403b5`）。
- **通读：** 已完成
- **核对的提交：** `26bab0789d05b7496bacef04f5c6b2541a4403b5`
- **README：** https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/README.md
- **维护方短描述：** Imitation learning algorithms with Co-training for Mobile ALOHA: ACT, Diffusion Policy, VINN
- **文档段落：** 入门指引
- **核对结论：** 该仓库为 Mobile ALOHA 的模仿学习与共训练官方实现，分叉自 `tonyzhaozh/act`，采用 MIT 协议（`detr/` 目录保留 DETR 的 Apache-2.0 声明）。代码在统一入口 `imitate_episodes.py` 与 `policy.py` 中支持 `ACTPolicy`（CVAE/可选 VQ 离散潜变量）、`DiffusionPolicy`（ResNet18 + SpatialSoftmax + `robomimic` `ConditionalUnet1D` + `DDIMScheduler` + EMA）与 `CNNMLPPolicy`，并附带 VINN 检索脚本、`train_actuator_network.py` 底盘执行器建模及 `compress_data.py` HDF5 JPEG 压缩工具。仿真评测通过 `sim_env.py` 与 `dm_control`/MuJoCo 提供 50 Hz（`DT = 0.02`）双臂任务 `TransferCubeTask` 与 `InsertionTask`。
- [README.md](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/README.md)
- [imitate_episodes.py](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/imitate_episodes.py)
- [policy.py](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/policy.py)
- [sim_env.py](https://github.com/MarkFzp/act-plus-plus/blob/26bab0789d05b7496bacef04f5c6b2541a4403b5/sim_env.py)
