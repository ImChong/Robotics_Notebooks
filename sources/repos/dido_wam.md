# DIDO 官方仓库

> 来源归档（repo）

- **标题：** DIDO: Distilling Interaction-Centric Dynamics into One-Step Denoising for World Action Models
- **类型：** repo
- **链接：** https://github.com/LoveJu1y/DIDO-WAM
- **arXiv：** <https://arxiv.org/abs/2609.15570>
- **入库日期：** 2026-09-16
- **一句话说明：** 把多步 WAM 去噪蒸馏为一步，用交互实体 bbox token + DINOv3 对齐，避免背景保留、接触动态丢失。
- **沉淀到 wiki：** [`wiki/entities/paper-dido-wam.md`](../../wiki/entities/paper-dido-wam.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 固定源码复核

- [`b0096c97` 入口](https://github.com/LoveJu1y/DIDO-WAM/blob/b0096c97d2e0d287cc249f223c074ef58d942ad3/policy/experiments/libero/eval_libero_action_worker.py)：核对 policy 下的 server–worker LIBERO 评测路线，和根 scripts/eval_libero.sh 默认一个本地试次的路线不同；worker 明确不支持同时可视化未来视频。
- 按稳定提交静态读代码；未安装依赖、加载检查点或运行仿真/真机。
