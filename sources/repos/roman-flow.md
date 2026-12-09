# RoMAN-Flow（konnyaku28/RoMAN-Flow）

- **URL：** <https://github.com/konnyaku28/RoMAN-Flow>
- **固定提交及许可：** [e2ea039](https://github.com/konnyaku28/RoMAN-Flow/tree/e2ea039737cd232436642ab37dc11e614afc4ffd)，MIT，另见第三方许可。
- **核对范围：** 官方 README、Zarr 入口、训练主循环、actor 更新、manifest 分发与仿真评测入口；未运行模型。
- **通读：** 已完成
- **权重：** <https://huggingface.co/wangshaoxuan/RoMAN-Flow>
- **论文：** [arXiv:2608.20208](https://arxiv.org/abs/2608.20208)

## 入口（README）

| 阶段 | 命令/脚本 |
|------|-----------|
| 环境 | `bash setup_env.sh` |
| LIBERO buffer | `scripts/prepare_libero_buffer.py` |
| 训练 | `main_torch.py`（IL → IQL → One-Step） |
| 批量评测 | `scripts/evaluate.py` + `WEIGHTS_ROOT` manifest |

## 状态（2026-08-22）

官方源码支持 LIBERO 和 RoboMimic Lift/Can/Square-MH。MetaWorld 数据准备和训练待发布，未见 Franka + XHand 实机入口。HF 清单和权重另行发布，核对版本 d883ed774ba83924255592fb645a476c77cdfd39；仅读取公开元数据，未下载检查点。

## wiki

- [`wiki/entities/paper-roman-flow.md`](../../wiki/entities/paper-roman-flow.md)
