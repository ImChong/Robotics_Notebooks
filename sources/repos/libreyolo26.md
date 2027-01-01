# LibreYOLO26 研究代码与基准

- **仓库：** <https://github.com/LibreYOLO/libreyolo26>
- **固定版本：** [47873d71d1b95d3c06532a5bb1ac725984bb1e7c](https://github.com/LibreYOLO/libreyolo26/tree/47873d71d1b95d3c06532a5bb1ac725984bb1e7c)，2026-12-28 Cite LibreYOLO26 with its Zenodo DOI。
- **运行库：** <https://github.com/LibreYOLO/libreyolo>（MIT 主库，与家族代码 Apache-2.0 分开；其 release NOTICE 明列相关路径及所移植上游提交）。
- **核对范围：** 2027-01-01 浅克隆，完整英文 README、benchmarks/README.md、LICENSE、NOTICE、CITATION.cff、pyproject.toml、25 任务/YAML 配置入口、核心 forward/neck/head/postprocess 与 MuAdamW、CLI、benchmarks/_load.py / accuracy.py / export.py / t4.py、公开 JSON 记录。源码关键调用核验，不宣称逐行读取大模型全部实现，不执行 GPU 推理或训练。
- **通读：** 已完成

## 代码与运行边界

研究仓 Python ≥3.10，训练额外依赖 torch≥2.6、timm、torchvision 等。CLI src/ly26/__main__.py 读取 YAML 后，对 cls 调 tasks/train_cls.main，其余 load_config→config_to_cli_args→core.main；core.LibreYOLO26.forward 取 HGNetv2 P2–P5、neck 融合 P3–P5 并按需取 P2，交 DecoupledDetectHead，分类从 tasks/cls.py 直接接 backbone。core.postprocess 经置信、合法框过滤及按类 batched_nms；训练 optimizer MuAdamW 将 Muon 矩阵更新与 AdamW 结合，具体参数以各 YAML 为准。benchmarks/export.py 读 checkpoint（weights_only=True）→_load / CleanExportWrapper → torch.onnx.export(opset17)，pose N=20（benchmark）；分类独立 builder，融合 BN。ONNX 图不含 NMS，生产库要另预处理与后处理。README 另提供 pip install libreyolo、LibreYOLO(model.pt).train/val/export，研究仓与主库各有入口。

## 原始实验记录

- Accuracy 引用 released checkpoint FP16，COCO val2017 完整 5,000 图（检测 box AP、分割 mask AP、姿态 keypoint AP），DOTA-v1.0 val 458 张整图缩放1024、ImageNet-1K val 50,000 图224。COCO confidence=.001/NMS IoU=.70，OBB .45、max_det1500。Seg/pose/OBB质量分数指数在 val 上选择，存在轻微有利偏差；Ultralytics pose 仅2,346含标注人图像，直接跨表比较需注意。其他族准确率及参数/FLOPs 多引用原方，OBB例外其他族由作者用 Ultralytics FP32 评估。
- t4.py：Tesla T4 on Modal、TensorRT10.9.0.34、batch1 FP16 I/O、卡预热150s、模型≥1 s/80 runs；两轮各300次 median（一轮反序），以 YOLOv8m 6.787ms 为基准校准时延，漂移>2%丢弃；非完整端到端。results.json 的检测 n 1.798ms、s3.781、m4.700、l8.545、xl13.997；不与外部不同硬件表直接比较。LibreYOLO26m 52.38 AP，YOLO26m原方53.1 AP，因此非每一规模每一指标绝对更好。
- RF100-VL 记录 rf100vl.json：每规模100个 test AP，等权复算 n57.721/s59.712/m60.186/l60.906/xl61.331（文件四舍五入57.72/59.71/60.19/60.91/61.33）。100 epochs、batch16、640、seed0、BF16、best val 选 ckpt、COCO 初始化新分类层、test conf=.001、NMS IoU=.65、max_det500。Roboflow YOLO26/YOLO11对照为官方 RF-DETR 记录、非同 recipe；训练脚本不公开，无法完全复现。M 60.19 vs YOLO26x60.0，4.70 vs14.478ms（基线检测模型计时，非100个重训练模型端到端），精度差仅0.19个百分点。
- 五任务25份配置按 CLI 实际路径成功加载（cls使用 read_config，其余 load_config），31个 src/benchmark/test Python文件 AST解析成功，CLI --help 输出正常；此容器无 torch、torchvision、timm，未执行 tensor forward、pytest 全套、TensorRT或权重下载。不以源码语法/配置解析冒充推理复现。

## 相关入口

- [官方发布与手册](../sites/libreyolo26-project.md)
- [权重来源与许可](../models/libreyolo26-hf.md)
- [独立知识节点](../../wiki/entities/libreyolo26.md)
