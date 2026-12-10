# CVHub520/X-AnyLabeling：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/CVHub520/X-AnyLabeling
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `52017c62` 核对 `README.md`、`README_zh-CN.md`、`LICENSE`、`pyproject.toml`、`anylabeling/__init__.py`、`anylabeling/app.py`、`anylabeling/app_info.py` 与 `anylabeling/views/mainwindow.py`
- **通读：** 已完成
- **核对的提交：** `52017c623014d5c8f23bce90761d9f1df9a8a9e1`
- **README：** https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/README.md
- **维护方短描述：** X-AnyLabeling: A lightweight, efficient, and unified cross-platform desktop application for annotating text, image, video, point cloud and m…
- **文档段落：** 引用信息
- **核对结论：** 该仓库（包名 `x-anylabeling-cvhub`，版本 `4.3.4`）是基于 PyQt6 构建的跨平台 AI 辅助数据标注桌面应用，支持文本、图像、视频与 3D 点云的分类、2D/OBB 检测、实例/语义分割、姿态估计、多目标跟踪、OCR、文档解析及视觉语言模型自动标注。命令行与 GUI 主入口均为 `anylabeling/app.py:main`（对应 console script `xanylabeling`），既支持直接启动 `MainWindow`/`LabelingWrapper` 交互界面，也提供 `convert`、`checks`、`version`、`config` 及内置 Ultralytics 训练子进程等 CLI 子命令。项目要求 Python `>=3.11`，按 `cpu`、`gpu`（CUDA 12.x）、`gpu-cu11`、`gpu-cu13` 互斥可选依赖区分 `onnxruntime` 与 `onnxruntime-gpu`，并支持接入 `TensorRT`、`OpenCV DNN`、`vLLM`、`SGLang` 或配套的 `X-AnyLabeling-Server` 远程推理服务；全仓采用 GPL-3.0 协议。
- [README.md](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/README.md)
- [pyproject.toml](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/pyproject.toml)
- [anylabeling/app.py](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/anylabeling/app.py)
- [anylabeling/views/mainwindow.py](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/anylabeling/views/mainwindow.py)
