# Anyverse-Dynamics/Phoenix-MWA

- **类型：** repo / robot-manipulation / world-action-model
- **链接：** <https://github.com/Anyverse-Dynamics/Phoenix-MWA>
- **项目页：** [官方项目页归档](../sites/phoenix-mwa.md)
- **论文：** [Phoenix-MWA arXiv v2](../papers/phoenix_arxiv_2611_24938.md)
- **模型入口：** <https://huggingface.co/AnyverseDynamics>
- **首次入库：** 2026-10-24
- **本次核对：** 2026-11-29
- **沉淀到 wiki：** [Phoenix-MWA](../../wiki/entities/paper-phoenix-mwa.md)

## 分支与真实入口

| 分支快照 | 已核对内容 | 范围 |
|----------|----------|------|
| [main @ b624f34](https://github.com/Anyverse-Dynamics/Phoenix-MWA/tree/b624f34d12431e7786c6f86a7259d08f5ba06d38) | `scripts/pretrain.sh`、`configs/phoenix_pretrain.yaml`、`scripts/pretrain.py`、`src/wam/runtime.py`、`src/wam/trainer.py`、`src/wam/training/{module,losses}.py` | Joint96 预训练；训练 wrapper 调用损失，并非基础 `WAM` 自行提供仿真 rollout |
| [encoder-pretrain @ fa35b1f](https://github.com/Anyverse-Dynamics/Phoenix-MWA/tree/fa35b1f448827644c54fe7748011530a9bcfd4fd) | `docs/encoder_pretrain/README.md`、`src/wam/encoder_pretrain/__main__.py`；以 `wam.encoder_pretrain` 做预检/训练启动 | 双教师训练，教师代码和权重在外部；未核实独立 CS-VAE 训练入口 |
| [post-train @ ceaa571](https://github.com/Anyverse-Dynamics/Phoenix-MWA/tree/ceaa5712419f5ff5d6f5baadac7192b24cc88fdd) | `scripts/eval_libero_plus.sh`、LIBERO-Pro / RoboCasa / RoboTwin 评测脚本和对应设置 | README 仍将 Bench2Dex、RoboDojo 的 benchmark 支持列为待发布 |
| [prometheus @ 83137af](https://github.com/Anyverse-Dynamics/Phoenix-MWA/tree/83137af111d04b45b15f9afc2f675775189d8f22) | `run.sh`、`docs/PHOENIX_RTC.md`、`phoenix/client.py`、环境及采集链路 | 集成示例，需相应 ROS2、机器人 SDK、权重与硬件，不能替代全部论文评测 |

`main` 顶层代码许可为 MIT，第三方模块与权重另见许可证。训练在离线环境读取本地 Wan 初始化权重、视觉编码器、缓存文本、manifest 和外部轨迹，克隆不会完整补齐 resources。

## 权重与数据

- [Phoenix-Pretrain](https://huggingface.co/AnyverseDynamics/Phoenix-Pretrain) 列有 `pretrain_256013.pt`，[Phoenix-Encoders](https://huggingface.co/AnyverseDynamics/Phoenix-Encoders) 列有 `dino110k.pt`、`csvae.pt`。
- 独立下游策略文件见 [LIBERO](https://huggingface.co/AnyverseDynamics/Phoenix-LIBERO)、[RoboCasa](https://huggingface.co/AnyverseDynamics/Phoenix-RoboCasa)、[RoboTwin](https://huggingface.co/AnyverseDynamics/Phoenix-RoboTwin)。不能直接继承源码许可；例如 RoboCasa 模型文件列表另含 CC BY-NC 4.0。
- 公开组织的 Hugging Face 数据集目录本次未列出 Phoenix 整合数据集；论文图 S7 标明含非公开来源，不能据摘要中的开放说明认定全部原始视频及轨迹已发布。
