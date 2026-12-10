---
type: entity
status: complete
project_id: repo-cvhub520-x-anylabeling
updated: '2026-12-10'
tags:
- repo
- github
summary: CVHub520/X-AnyLabeling 的独立仓库级详情；基于 PyQt6 与 ONNX Runtime 等后端的跨平台 AI 辅助图像、视频与 3D 点云标注桌面工具。
code: https://github.com/CVHub520/X-AnyLabeling
repository_owner: CVHub520
original:
- ../../sources/repos/repo-cvhub520-x-anylabeling.md
sources:
- ../../sources/repos/repo-cvhub520-x-anylabeling.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# X-AnyLabeling 仓库详情 | CVHub520/X-AnyLabeling

## 一句话定义

`CVHub520/X-AnyLabeling` 是基于 PyQt6 的跨平台 AI 辅助数据标注桌面应用与 CLI 工具集，统一覆盖文本、图像、视频、3D 点云与多模态数据的交互标注、模型预标注及多格式转换导出。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GUI | Graphical User Interface | 图形用户界面，本应用基于 `PyQt6` 与 `PyQt6-WebEngine` 构建 |
| OBB | Oriented Bounding Box | 旋转目标框，本工具支持的旋转目标检测与跟踪标注形式 |
| OCR | Optical Character Recognition | 光学字符识别，集成 PP-OCRv4/v5/v6 与文档版面解析模型 |
| VLM | Vision-Language Model | 视觉语言模型，用于图像描述、视觉问答与多模态标注输出 |

## 为什么重要

在机器人感知与具身视觉数据准备阶段，团队常需在检测框、实例掩码、旋转框、多目标跟踪、3D 点云与 VLM 对话格式之间反复切换工具。`CVHub520/X-AnyLabeling` 将传统手工标注画布（继承致敬 AnyLabeling、LabelMe、LabelImg 等工具栈）与 `ONNX Runtime`、`TensorRT`、`vLLM`/`SGLang` 及 `X-AnyLabeling-Server` 远程推理整合进单一桌面平台，并内置 `COCO`、`VOC`、`YOLO`、`DOTA`、`MOT`、`ShareGPT` 等格式转换器，可作为多模态数据集构建的工程底座。

## 核心机制与资料入口

- **统一 CLI 与桌面入口（`anylabeling/app.py` & `pyproject.toml`）**：包名为 `x-anylabeling-cvhub`（版本 `4.3.4`），暴露入口命令 `xanylabeling = "anylabeling.app:main"`。`main()` 先解析子命令并分流至 `special` 路由表：无图形界面的 `checks`（环境检测）、`convert`（如 `yolo2xlabel` / `xlabel2yolo` 格式转换）、`version`、`config`（输出 `.xanylabelingrc` 路径）以及内部训练子进程 `train-worker` / `training-worker`；不匹配子命令时则初始化工作目录与配置，进入 PyQt6 GUI 主流程。
- **GUI 初始化与工作流（`anylabeling/app.py` & `anylabeling/views/mainwindow.py`）**：程序在 WSL + Wayland 下会自动探测并将 `QT_QPA_PLATFORM` 设为 `xcb`，按 `.xanylabelingrc` 加载主题、字体、翻译 `.qm` 文件及 Qt 图像内存分配上限（`QImageReader.setAllocationLimit`），随后创建 `MainWindow`（内部封装核心标注组件 `LabelingWrapper`），并挂载异步更新检查器 `UpdateController`。
- **模型配置与多推理后端（`anylabeling/configs/auto_labeling/*.yaml` & `README.md`）**：仓库在 `anylabeling/configs/auto_labeling/` 下维护了大量开箱即用的模型配置 YAML（覆盖 YOLO 系列、D-FINE、RT-DETR、DepthAnything、SAM 1/2/3/3.1、PP-OCR、Florence2 等），通过 `onnxruntime`（CPU/GPU）、`TensorRT`、`OpenCV DNN`、`vLLM`、`SGLang` 或配套远程服务 `X-AnyLabeling-Server` 执行本地或远端推理。

### 项目流程

```mermaid
flowchart LR
  CLI["xanylabeling 入口<br/>(anylabeling/app.py:main)"] --> ROUTE{"是否命中子命令?"}
  ROUTE -->|"checks / convert / train-worker"| CMD["执行无界面 CLI 任务<br/>(converter / checks / trainer)"]
  ROUTE -->|"默认 GUI 模式"| CFG["加载 .xanylabelingrc 与 Qt 主题/翻译"]
  CFG --> WIN["启动 MainWindow 与 LabelingWrapper"]
  WIN --> INFER["本地推理 (ONNX Runtime / TensorRT) <br/>或远程推理 (X-AnyLabeling-Server / VLM)"]
  INFER --> EXP["导出 COCO / VOC / YOLO / DOTA / ShareGPT"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as "用户终端 / 桌面"
  participant App as "anylabeling/app.py (main)"
  participant Config as "anylabeling/config.py (get_config)"
  participant Qt as "QtWidgets.QApplication"
  participant Win as "MainWindow (mainwindow.py)"
  participant Wrapper as "LabelingWrapper"
  User->>App: "运行 xanylabeling [--filename/--config/子命令]"
  App->>App: "set_work_directory(args.work_dir)"
  alt "子命令在 special 字典中 (convert / checks / train-worker)"
    App->>App: "分发至对应 CLI handler 并退出"
  else "GUI 启动流程"
    App->>Config: "get_config(config_file_or_yaml, config_from_args)"
    Config-->>App: "返回合并后的运行配置"
    App->>Qt: "初始化 QApplication、主题样式表与 QTranslator"
    App->>Win: "创建 MainWindow(app, config, filename, output)"
    Win->>Wrapper: "构造 LabelingWrapper 核心标注画布"
    App->>Win: "win.showMaximized() 并进入 app.exec()"
  end
```

*图依据：基于 `pyproject.toml`、`anylabeling/app.py`、`anylabeling/app_info.py` 与 `anylabeling/views/mainwindow.py` 源码整理。*

## 工程实践

- **互斥的运行时 Extras**：`pyproject.toml` 要求 Python `>=3.11`，并在 `[tool.uv]` 中显式声明 `cpu`、`gpu`（CUDA 12.x，`onnxruntime-gpu>=1.18.1,<1.27.0`）、`gpu-cu11`（CUDA 11.x，`numpy<2.0.0`）与 `gpu-cu13`（CUDA 13.x）四组 extra 互相冲突，安装时不得同时安装 `onnxruntime` 与 `onnxruntime-gpu`。
- **线程与显示环境变量**：`anylabeling/app.py` 在导入数值与 Qt 库前强制将 `MKL_NUM_THREADS`、`NUMEXPR_NUM_THREADS` 与 `OMP_NUM_THREADS` 设为 `"1"` 以避免多线程环境下 `np.linalg.solve` 触发总线错误；Linux 下若在 WSL Wayland 环境启动会自动切换至 `xcb`，也可通过 `--qt-platform` 与 `--qt-image-allocation-limit` 覆写默认行为。
- **训练与离线转换**：`xanylabeling convert` 支持无 GUI 批量格式转换；内置的 `train-worker` / `training-worker` 子命令则通过独立子进程调用 `anylabeling.services.auto_training.ultralytics` 执行模型训练。

## 局限

- 本页是对提交 `52017c62` 的静态源码与文档核对，未实际启动 PyQt6 界面、加载 AI 模型权重或运行标注/转换测试。
- 仓库采用 `GPL-3.0` 开源许可，且贡献 PR 需签署 `CLA.md`；在商业闭源软件中直接集成或静态打包分发需严格评估 GPL-3.0 传染性条款。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/CVHub520/X-AnyLabeling)
- [核对的 README](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/README.md)
- [中文 README_zh-CN.md](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/README_zh-CN.md)
- [包配置 pyproject.toml](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/pyproject.toml)
- [主入口 anylabeling/app.py](https://github.com/CVHub520/X-AnyLabeling/blob/52017c623014d5c8f23bce90761d9f1df9a8a9e1/anylabeling/app.py)
- [档案与版本信息](../../sources/repos/repo-cvhub520-x-anylabeling.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
