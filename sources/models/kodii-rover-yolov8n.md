# Rover Navigation Stack YOLOv8n

- **类型：** 论文评估权重与检测日志
- **链接：** [Hugging Face 模型卡](https://huggingface.co/StrongUzumaki/rover-navigation-stack-yolov8n) · [核对的发布文件树](https://huggingface.co/StrongUzumaki/rover-navigation-stack-yolov8n/tree/69c8e0302078ce4d9161089536776e96246b21e8)
- **版本与许可：** nav-arrows-v5 的 epoch 147，发布者将模型卡标记为 MIT。
- **公开文件：** best.pt、训练参数与逐轮结果、data.yaml、验证及测试图表、eval/summary.json、eval/val.log、bench_jetson.py。模型卡给出 TensorRT INT8 导出命令，文件树未列可直接使用的 .engine。
- **复现口径：** 模型卡图像划分与论文 v2 有差异，逐张复核前不能用模型卡样本数解读论文表 2–3。官方 CV 仓中附的是论文注明的较旧权重。
- **关联：** [论文归档](../papers/kodii-rover-navigation.md) · [数据集](../datasets/kodii-rover-navigation.md)
