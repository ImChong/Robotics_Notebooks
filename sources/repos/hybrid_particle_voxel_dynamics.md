# 3D World Simulator 官方仓库与物料

- **源代码：** [jwang771/3d-world-simulator](https://github.com/jwang771/3d-world-simulator)（MIT），核对提交 [e17a08a](https://github.com/jwang771/3d-world-simulator/tree/e17a08a20ce91561cfac6052410301c48a7a5456)。
- **实物料：** [Hugging Face 固定快照](https://huggingface.co/datasets/jwang771/3d-world-simulator/tree/86c6dde19734f77f9f538538f195d4327144cfe0)，2026-12-02 查目录。四个任务均列出 `vae.pth`、`dynamics.pth`、演示种子和配置；处理后 HDF5 分别为 assembly 210、cloth 210、pusht 210、box 112 集。文件清单不是下载完整性、许可或复跑证明。
- **范围：** [GitHub Releases](https://github.com/jwang771/3d-world-simulator/releases) 无正式发行；README 指向 Hub 而非此处。附带 Deform360 脚本，但四任务权重不证明开放论文全部六任务或 Deform360 预训练权重。代码 MIT 不替代数据与权重许可。
- **源码入口：** `processing/README.md`、`scripts/train_vae.py`、`scripts/export_latents.py`、`scripts/train_dynamics.py`、`demo/server_fast.py`、`demo/session.py`、`docs/data.md`。只核验代码与文件清单，未运行 GPU 演示。
