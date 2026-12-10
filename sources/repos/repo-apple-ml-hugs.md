# apple-aiml-research/ml-hugs：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/apple-aiml-research/ml-hugs
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `86ebe5522a384fc553f07f090b63a76dd4af8d33` 下的 `README.md`、`LICENSE`、`requirements.txt`、`main.py`、`scripts/evaluate.py`、`hugs/cfg/config.py`、`hugs/datasets/neuman.py`、`hugs/losses/loss.py` 与 `hugs/trainer/gs_trainer.py`。
- **通读：** 已完成
- **收录时入口：** https://github.com/apple/ml-hugs（当前 GitHub 指向上述仓库）
- **核对的提交：** `86ebe5522a384fc553f07f090b63a76dd4af8d33`
- **README：** https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/README.md
- **维护方短描述：** Official repository of HUGS: Human Gaussian Splats (CVPR 2024)
- **核对结论：** 该仓库为 CVPR 2024 论文《HUGS: Human Gaussian Splats》的官方参考实现，基于 3D Gaussian Splatting（3DGS）与 SMPL 参数化人体先验从单目视频联合重建可驱动人体与静态背景场景。主训练入口为 `main.py`（通过 OmegaConf 加载 `cfg_files/release/neuman/` 下的 `human`、`scene` 或 `human_scene` 配置并实例化 `GaussianTrainer`），评测与新姿态动画渲染由 `scripts/evaluate.py` 及 `GaussianTrainer.validate()`/`animate()` 承担。项目依赖 `smplx`、`open3d`、`libigl`、`lpips` 与 `pytorch3d`，需用户自行申请 SMPL 模型与 AMASS 动作数据，并受 Apple 附带非标准 `LICENSE` 及上游 3DGS 非商用许可限制；本次核对未安装 CUDA 环境或运行训练评测。
- [README.md](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/README.md)
- [main.py](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/main.py)
- [hugs/trainer/gs_trainer.py](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/hugs/trainer/gs_trainer.py)
- [scripts/evaluate.py](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/scripts/evaluate.py)
