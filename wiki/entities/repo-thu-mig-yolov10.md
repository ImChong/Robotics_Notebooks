---
type: entity
status: complete
project_id: repo-thu-mig-yolov10
updated: '2026-12-10'
tags:
- repo
- github
summary: THU-MIG/yolov10 是 NeurIPS 2024 无 NMS 端到端目标检测器 YOLOv10 的官方 PyTorch 实现，基于 ultralytics 扩展一致双重分配、v10postprocess 推理及 ONNX/TensorRT 导出。
code: https://github.com/THU-MIG/yolov10
repository_owner: THU-MIG
original:
- ../../sources/repos/repo-thu-mig-yolov10.md
sources:
- ../../sources/repos/repo-thu-mig-yolov10.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# yolov10 仓库详情 | THU-MIG/yolov10

## 一句话定义

`THU-MIG/yolov10` 是清华大学媒体计算实验室（THU-MIG）开源的实时端到端目标检测模型 YOLOv10（NeurIPS 2024，`arXiv:2405.14458`）官方代码库，通过一致双重分配消除推理期非极大值抑制（NMS）后处理。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| NMS | Non-Maximum Suppression | 非极大值抑制，传统 YOLO 后处理瓶颈；YOLOv10 在推理期通过 `one2one` 头将其消除 |
| ONNX | Open Neural Network Exchange | 开放神经网络交换格式，支持以端到端无 NMS 图形式导出与推理 |
| FLOPs | Floating Point Operations | 浮点运算量，README 用于衡量 N/S/M/B/L/X 六个尺度模型的计算开销 |
| AGPL-3.0 | GNU Affero General Public License v3.0 | 仓库继承自 `ultralytics` 的强传染性开源协议 |

## 为什么重要

在机器人感知与视觉伺服等实时闭环链路中，检测延迟不仅取决于骨干网络计算量，也受限于 NMS 带来的非确定性后处理耗时与部署复杂度。`THU-MIG/yolov10` 在保留 `ultralytics` 训练/导出工具链习惯的同时，给出了无 NMS 端到端检测与 N/S/M/B/L/X 全系列轻量权重（其中 YOLOv10-N 仅 2.3M 参数），方便直接导出为 ONNX 或 TensorRT 引擎接入边缘感知节点。

## 核心机制与资料入口

- **封装入口与 `YOLOv10` 类（`ultralytics/models/yolov10/model.py`）**：继承 `ultralytics.engine.model.Model` 与 `PyTorchModelHubMixin`，支持 `YOLOv10.from_pretrained('jameslahm/yolov10{n/s/m/b/l/x}')`、本地 `.pt` 加载及 `yolo` CLI 调用，并将 `detect` 任务映射至 `YOLOv10DetectionModel`、`YOLOv10DetectionTrainer`、`YOLOv10DetectionValidator` 与 `YOLOv10DetectionPredictor`。
- **一致双重分配与无 NMS 推理（`predict.py` / `val.py`）**：训练阶段同时保留一对多与一对一监督信号；推理与验证阶段，`YOLOv10DetectionPredictor.postprocess()` 与 `YOLOv10DetectionValidator.postprocess()` 在遇到字典输出时直接选取 `preds["one2one"]`，当输出张量最后一维非 6（即未集成 top-k 过滤的原生输出）时调用 `ops.v10postprocess()` 提取高分框并经 `ops.xywh2xyxy` 与置信度阈值过滤，全程无需 `cv2.dnn.NMSBoxes` 等 NMS 步骤。
- **演示、导出与周边生态**：根目录提供 `app.py` Gradio 交互演示脚本；支持 `model.export(format='onnx'/'engine')` 生成端到端推理模型；`examples/` 目录沿袭上游保留了 `YOLOv8-CPP-Inference`、`YOLOv8-LibTorch-CPP-Inference` 与 `YOLOv8-ONNXRuntime-CPP` 示例。此外，`README.md` 顶部还标注了团队后续工作 **YOLOE**（`THU-MIG/yoloe`，开放词汇实时检测与分割）。

### 项目流程

```mermaid
flowchart LR
    Data["标注数据集 (COCO / 自定义 YAML)"] --> Train["YOLOv10DetectionTrainer (一致双重分配训练)"]
    Train --> Pt["训练权重 (.pt) 或 HF Hub 模型"]
    Pt --> Export["yolo export (端到端 ONNX / TensorRT)"]
    Pt --> Pred["YOLOv10DetectionPredictor (one2one + v10postprocess)"]
    Export --> Pred
    Pred --> Out["Results 边界框与类别输出 (无 NMS)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant User as "CLI (yolo) / app.py"
    participant Model as "YOLOv10 (model.py)"
    participant Net as "YOLOv10DetectionModel"
    participant Pred as "YOLOv10DetectionPredictor (predict.py)"

    User->>Model: "from_pretrained() 或 predict() / val() / export()"
    Model->>Pred: "按 task_map 实例化 Predictor"
    User->>Pred: "传入图像或视频帧 (imgsz, conf)"
    Pred->>Net: "前向推理得到原始预测"
    Net-->>Pred: "返回 dict(one2one) 或 6 维/张量输出"
    Pred->>Pred: "postprocess() 取 one2one 并执行 v10postprocess 与阈值过滤"
    Pred-->>User: "返回缩放回原图尺度的 Results"
```

> 图依据：基于 `ultralytics/models/yolov10/model.py`、`ultralytics/models/yolov10/predict.py`、`ultralytics/models/yolov10/val.py` 及 `app.py` 整理。

## 工程实践

- **安装与环境隔离**：`pyproject.toml` 将包名仍定义为 `ultralytics` 并注册全局 `yolo` 命令，因此在同一 Conda 环境中使用 `pip install -e .` 时会覆盖官方原版 `ultralytics` 包，建议按 `README.md` 创建独立 `yolov10` Conda 环境（`python=3.9`、`torch==2.0.1` 等见 `requirements.txt`）。
- **测速务必使用导出格式**：`README.md` 特别提示，直接用未导出的 PyTorch 权重测延迟会触发 `v10Detect` 中冗余的 `cv2` 与 `cv3` 操作导致延迟偏高；公平测速应先运行 `yolo export ... format=onnx opset=13 simplify` 或 `format=engine half=True` 后再测推理。
- **许可证合规注意**：仓库根目录 `LICENSE` 与 `pyproject.toml` 均为 **AGPL-3.0**（强网络传染性开源协议），商业闭源产品或服务端部署前须评估合规要求或向版权方确认商业授权。

## 局限

本页面是在固定提交 `453c6e38a51e` 下的静态代码核对结果，未安装 `requirements.txt` 依赖、下载 Hugging Face 权重或复现 COCO `AP` 与 TensorRT 延迟基准；此外仓库内的 `examples/YOLOv8-*` C++ 示例代码源自上游模板（包含 NMS 逻辑），不能直接等同于 YOLOv10 无 NMS 导出格式的 C++ 后处理代码。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/THU-MIG/yolov10)
- [核对的 README](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md)
- [YOLOv10 封装源码 model.py](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/models/yolov10/model.py)
- [YOLOv10 推理后处理 predict.py](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/models/yolov10/predict.py)
- [pyproject.toml](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/pyproject.toml)
- [档案与版本信息](../../sources/repos/repo-thu-mig-yolov10.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
