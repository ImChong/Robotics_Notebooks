# THU-MIG/yolov10：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/THU-MIG/yolov10
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`pyproject.toml`、`requirements.txt`、`app.py`、`ultralytics/models/yolov10/__init__.py`、`model.py`、`predict.py`、`val.py` 及 `examples/YOLOv8-*` 推理示例（pinned commit `453c6e38a51e9d1d5a2aa5fb7f1014a711913397`）。
- **通读：** 已完成
- **核对的提交：** `453c6e38a51e9d1d5a2aa5fb7f1014a711913397`
- **README：** https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md
- **维护方短描述：** YOLOv10: Real-Time End-to-End Object Detection [NeurIPS 2024]
- **核对结论：** 该仓库为 NeurIPS 2024 论文 *YOLOv10: Real-Time End-to-End Object Detection*（`arXiv:2405.14458`）的官方 PyTorch 实现，基于 `ultralytics` 代码骨架扩展（`pyproject.toml` 声明 AGPL-3.0 协议并保留 `yolo` CLI 入口）。核心新增 `ultralytics/models/yolov10/` 模块（`YOLOv10`、`YOLOv10DetectionPredictor`、`YOLOv10DetectionValidator`、`YOLOv10DetectionTrainer`），通过一致双重分配（training 时一对多与一对一头并行、推理时仅走 `one2one` 分支与 `ops.v10postprocess`）实现无 NMS 端到端目标检测，并支持导出端到端 ONNX / TensorRT 引擎与 Gradio 演示 `app.py`。`README.md` 顶部亦附有后续项目 YOLOE（`THU-MIG/yoloe`）的跳转公告，并提示测速需基于导出格式以避免未导出 PyTorch 前向中 `v10Detect` 的冗余头开销。
- [README.md](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md)
- [pyproject.toml](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/pyproject.toml)
- [ultralytics/models/yolov10/model.py](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/models/yolov10/model.py)
- [ultralytics/models/yolov10/predict.py](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/models/yolov10/predict.py)
