# vietanhdev/anylabeling：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/vietanhdev/anylabeling
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`pyproject.toml`、`requirements.txt`、`anylabeling/app_info.py`、`anylabeling/app.py`、`anylabeling/views/mainwindow.py` 与 `anylabeling/services/auto_labeling/runtime.py`（提交 `88ec02acf1`）。
- **通读：** 已完成
- **核对的提交：** `88ec02acf18cb3dff49b70fdea606bc5d5b79140`
- **README：** https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/README.md
- **维护方短描述：** Effortless AI-assisted data labeling with AI support from YOLO, Segment Anything (SAM+SAM2/2.1+SAM3), MobileSAM!!
- **文档段落：** 入门指引、引用信息
- **核对结论：** AnyLabeling（当前开发版 `app_info.py` 标为 `0.4.44`，README 最新稳定发行版为 `v0.4.43`）是基于 Python 3.11+、PyQt6 与 ONNX Runtime 构建的跨平台 AI 辅助图像标注桌面工具，融合了 LabelImg 与 LabelMe 的几何标注交互（多边形、矩形、圆、线段、点）以及自动标注模型管线（支持 YOLOv8 目标检测、SAM/MobileSAM/SAM 2/SAM 2.1 点框交互分割、SAM 3 开放词汇文本提示分割及 OCR/KIE）。软件通过 `pyproject.toml` 注册 CLI 入口 `anylabeling.app:main`，加载 YAML 配置（默认 `~/.anylabelingrc`）、多语言翻译与主题后启动 `MainWindow`（封装 `LabelingWrapper`）；底层推理模块 `services/auto_labeling/runtime.py` 通过 `select_onnx_providers()` 与 `ANYLABELING_DEVICE` 环境变量统一调度 CPU、CUDA、CoreML、DirectML、OpenVINO、QNN、VitisAI、CANN、TensorRT 等 ONNX Runtime 执行后端并自动回退至 CPU。项目以 GPL-3.0 协议开源，首次使用相应模型时会自动联网下载 ONNX 权重。本次核对仅基于静态源码与配置文件，未启动 Qt GUI 或运行模型推理。
- [README.md](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/README.md)
- [pyproject.toml](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/pyproject.toml)
- [anylabeling/app.py](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/anylabeling/app.py)
- [anylabeling/services/auto_labeling/runtime.py](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/anylabeling/services/auto_labeling/runtime.py)
