# Primotion Yuheng 官方推理源码核对

- **仓库：** <https://github.com/primotion-ai/Yuheng>
- **固定提交：** [9c761aadfa2f3f67b4be1358971063280e7eca58](https://github.com/primotion-ai/Yuheng/tree/9c761aadfa2f3f67b4be1358971063280e7eca58)
- **核对范围：** README、`example_inference.py`、`yuheng/inference.py`、`prompt.py`、`model.py`、`releases.py`。源码为静态核对；未下载权重、未运行示例。资产目录 LICENSE 不代替仓库全局或权重许可。

公版接受 2–11 张参考图、非递减有限锚值及至少一个非零锚区间；预测可以跨查询帧下降。输出是锚值的软加权，分数回映到首末锚区间；末锚可以只是片段终点。仓库示例对成功与失败文件夹逐帧写 JSON，不等同于采集关节状态或调策略。4B 和 27B 权重卡均公开；作者 README 的 CUDA 示例中，4B FP16 常驻权重 8.27 GiB，B200 上示例的分配峰值 8.92 GiB，不能据此承诺在 8GB 显卡上直接运行。默认 FP16 与论文评测精度不同。
