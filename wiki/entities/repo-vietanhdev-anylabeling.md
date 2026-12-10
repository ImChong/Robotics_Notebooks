---
type: entity
status: complete
project_id: repo-vietanhdev-anylabeling
updated: '2026-12-10'
tags:
- repo
- github
summary: vietanhdev/anylabeling 的独立仓库级详情；梳理基于 PyQt6 与 ONNX Runtime 的 AI 辅助图像标注桌面应用架构、SAM/YOLO 推理后端调度及 GPL-3.0 授权边界。
code: https://github.com/vietanhdev/anylabeling
repository_owner: vietanhdev
original:
- ../../sources/repos/repo-vietanhdev-anylabeling.md
sources:
- ../../sources/repos/repo-vietanhdev-anylabeling.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# anylabeling 仓库详情 | vietanhdev/anylabeling

## 一句话定义

`vietanhdev/anylabeling` 是结合 LabelImg/LabelMe 交互界面与 YOLOv8、Segment Anything（SAM/SAM2/SAM3）、OCR 等本地 ONNX Runtime 模型的开源 AI 辅助图像标注桌面工具。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| SAM | Segment Anything Model | 通用图像分割大模型家族，AnyLabeling 支持 SAM、MobileSAM、SAM 2/2.1（点/框）及 SAM 3（文本提示） |
| KIE | Key Information Extraction | 关键信息抽取，仓内支持的文本检测、识别与结构化标注任务之一 |
| NPU | Neural Processing Unit | 神经网络加速单元，`runtime.py` 支持 Intel OpenVINO、Qualcomm QNN、AMD VitisAI 与 Ascend CANN |
| GPL-3.0 | GNU General Public License v3.0 | 本项目采取的强传染性开源软件许可证 |

## 为什么重要

在机器人视觉抓取数据集制作、物体掩膜标注与检测微调前的数据准备阶段，纯手工勾画多边形耗时极高。AnyLabeling 通过单一轻量桌面应用整合多边形/矩形标注与本地 ONNX 模型（无需搭建独立推理服务器），并支持多硬件加速器与离线打包分发，适合作为具身视觉数据采集后的快速标注前端。

## 核心机制与资料入口

仓库默认分支为 `main`，采用 GPL-3.0 协议开源，要求 Python >= 3.11（推荐 3.12）：

1. **桌面应用启动与界面架构（`anylabeling/app.py`、`anylabeling/views/`）**：
   - `pyproject.toml` 将 `anylabeling` CLI 入口绑定至 `anylabeling.app:main`。
   - `main()` 先固定 BLAS/OMP 线程环境变量以避免多线程数值库冲突，解析 `--config`（默认 `~/.anylabelingrc`）、`--labels`、`--theme` 等参数，加载 Qt 多语言资源与 `AppTheme`，实例化 `MainWindow`（`anylabeling/views/mainwindow.py`）并挂载核心画布组件 `LabelingWrapper`。
2. **多模型自动标注与硬件加速调度（`anylabeling/services/auto_labeling/runtime.py`）**：
   - 支持 **YOLOv8**（目标检测）、**SAM / MobileSAM / SAM 2 / SAM 2.1**（点与框提示分割）、**SAM 3**（集成 `osam` CLIP 分词器支持开放词汇文本提示）及 OCR/车道线/旋转框等任务。
   - `get_onnx_providers()` 读取环境变量 `ANYLABELING_DEVICE` 或包级默认配置 `__preferred_device__`（默认 `"CPU"`），经 `select_onnx_providers()` 按固定优先级（GPU/AUTO 优先 CUDA、CoreML、DirectML、ROCm、MIGraphX、OpenVINO 等，NPU 优先 QNN、OpenVINO、VitisAI、CANN）选择 ONNX Runtime Execution Provider，并在缺失时自动回退至 `CPUExecutionProvider`；`get_onnx_provider_options()` 为 OpenVINO NPU 与 Qualcomm QNN 注入对应设备参数。
3. **跨平台构建与打包（`scripts/`）**：
   - 提供 `scripts/build_executable.sh`（PyInstaller 单可执行文件）、`scripts/compile_languages.py`（基于 `pyside6-rcc` 重建 Qt 资源与多语言文件）以及面向 Linux/Windows/macOS CPU 与 GPU 的发行工作流。

### 应用运行与标注流程

```mermaid
flowchart LR
    A["启动 anylabeling (app.py:main)"] --> B["加载 ~/.anylabelingrc 与 Qt 界面 (MainWindow)"]
    B --> C["用户加载图像并选择自动标注模型 (YOLO / SAM / SAM3)"]
    C --> D["runtime.py 按 ANYLABELING_DEVICE 选择 ONNX Execution Provider"]
    D --> E["执行本地 ONNX 推理生成多边形/边界框候选"]
    E --> F["人工微调并导出 JSON/标签文件"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "标注人员 / CLI"
    participant App as "anylabeling.app:main()"
    participant Win as "MainWindow & LabelingWrapper"
    participant RT as "auto_labeling/runtime.py"
    participant ORT as "ONNX Runtime Session"

    User->>App: 执行 anylabeling [filename] [--theme]
    App->>App: get_config() 解析 ~/.anylabelingrc 与 CLI 参数
    App->>Win: 实例化 MainWindow() 并初始化 LabelingWrapper
    Win->>User: 显示主窗口与图像画布
    User->>Win: 选择模型并输入点/框/文本提示
    Win->>RT: get_onnx_providers() & get_onnx_provider_options()
    RT-->>Win: 返回选定的 Provider (如 CUDA/CoreML/CPU)
    Win->>ORT: 首次按需下载权重并执行推理
    ORT-->>Win: 返回掩膜轮廓或检测框渲染至画布
```

> 图依据：`pyproject.toml`、`anylabeling/app.py`、`anylabeling/views/mainwindow.py` 与 `anylabeling/services/auto_labeling/runtime.py` 源码。

## 工程实践

- **ONNX Runtime 变体互斥安装**：`README.md` 与 `pyproject.toml` 特别提醒：`onnxruntime`、`onnxruntime-gpu`、`onnxruntime-openvino` 与 `onnxruntime-qnn` 在同一 Python 环境中只能安装其一；其中 `gpu` extra 限制 `onnxruntime-gpu>=1.20.0,<1.27` 以保持与 CUDA 12 驱动的广泛兼容，macOS 用户可选装 `anylabeling[macos]` 并设置 `ANYLABELING_DEVICE=COREML`。
- **离线部署需预先缓存权重**：默认情况下，YOLOv8 与 SAM 系列模型权重将在首次选中时从远端自动下载，在无外网环境使用前需先行下载权重文件或使用已包含资源的离线构建包。

## 局限

本文档是对上游提交 `88ec02acf1` 的静态源码与配置文件核对，并非图形界面交互、模型自动下载或 NPU/GPU 推理性能验证报告。未在带显示器的桌面环境中启动 `MainWindow`，也未实测 SAM 3 或 YOLOv8 模型推理耗时；源码采用 GPL-3.0 协议，二次集成或闭源分发时需遵守 GPL 开源传染义务，且预训练模型自身亦受原发布方条款约束。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/vietanhdev/anylabeling)
- [核对的 README](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/README.md)
- [包定义与依赖 pyproject.toml](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/pyproject.toml)
- [应用启动入口 app.py](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/anylabeling/app.py)
- [ONNX 推理运行时调度 runtime.py](https://github.com/vietanhdev/anylabeling/blob/88ec02acf18cb3dff49b70fdea606bc5d5b79140/anylabeling/services/auto_labeling/runtime.py)
- [档案与版本信息](../../sources/repos/repo-vietanhdev-anylabeling.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
