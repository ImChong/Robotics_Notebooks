# deepinsight/insightface：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/deepinsight/insightface
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`python-package/setup.py`、`python-package/insightface/app/face_analysis.py`、`examples/demo_analysis.py`、`examples/person_analysis/demo.py`、`server/pyproject.toml`、`server/backend/insightface_server/app.py`、`detection/scrfd/tools/train.py`、`detection/retinaface/train.py`、`alignment/heatmap/train.py`、`alignment/synthetics/trainer_synthetics.py` 与 `parsing/dml_csr/train.py`（提交 `c6c3af7bd2`）。
- **通读：** 已完成
- **核对的提交：** `c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52`
- **README：** https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/README.md
- **维护方短描述：** State-of-the-art 2D and 3D Face Analysis Project
- **文档段落：** 入门指引、评测说明、数据入口说明、引用信息
- **核对结论：** InsightFace 是涵盖人脸检测（RetinaFace、SCRFD）、人脸识别（ArcFace、SubCenter ArcFace、Partial FC、VPL）、关键点对齐（SDUNets、SimpleRegression、Synthetics）、人脸解析（DML-CSR）、3D 重建与全身/人脸联合重识别（PersonAnalysis、PrivateFrame）的 2D/3D 人脸分析工程套件。其 Python SDK（`python-package/`）基于 `onnxruntime` 封装 `FaceAnalysis` 与 `PersonAnalysis` 等应用入口，自动选择 CoreML/CUDA/CPU 执行提供器并支持可选 RGB 活体检测插件（`addons=['liveness']`）；自托管服务端 `insightface-server`（`server/`）则基于 FastAPI、ONNX Runtime 与 SQLite 提供 REST API 与检索 UI；此外仓内还包含基于 PyTorch/MMDetection/PyTorch Lightning 与 MXNet 的多套训练代码以及 C++ SDK `InspireFace`。许可方面需严格区分代码与模型：README 声明源码采用 MIT 协议，但带标注训练数据及官方预训练/自动下载模型仅限非商业研究用途（部分商用模型包或换脸模型需单独联系授权）。本次核对仅基于静态源码与配置文件，未运行推理或训练任务。
- [README.md](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/README.md)
- [python-package/insightface/app/face_analysis.py](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/python-package/insightface/app/face_analysis.py)
- [examples/demo_analysis.py](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/examples/demo_analysis.py)
- [server/backend/insightface_server/app.py](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/server/backend/insightface_server/app.py)
