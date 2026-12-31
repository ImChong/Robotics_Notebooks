# Primotion Yuheng 官方推理源码核对

- **2026-12-17 复核：** [官方 Hugging Face 模型卡](https://huggingface.co/primotion-ai/Yuheng#models--repository-layout) 列 4B 单文件与 27B 的 22 个分片，分别约 17.76 GB、104.35 GB 下载量；未下载权重。

- **仓库：** <https://github.com/primotion-ai/Yuheng>
- **固定提交：** [9c761aadfa2f3f67b4be1358971063280e7eca58](https://github.com/primotion-ai/Yuheng/tree/9c761aadfa2f3f67b4be1358971063280e7eca58)
- **核对范围：** README、`example_inference.py`、`yuheng/inference.py`、`prompt.py`、`model.py`、`releases.py`。源码为静态核对；未下载权重、未运行示例。资产目录 LICENSE 不代替仓库全局或权重许可。

公版接受 2–11 张参考图、非递减有限锚值及至少一个非零锚区间；预测可以跨查询帧下降。输出是锚值的软加权，分数回映到首末锚区间；末锚可以只是片段终点。仓库示例对成功与失败文件夹逐帧写 JSON，不等同于采集关节状态或调策略。4B 和 27B 权重卡均公开；作者 README 的 CUDA 示例中，4B FP16 常驻权重 8.27 GiB，B200 上示例的分配峰值 8.92 GiB，不能据此承诺在 8GB 显卡上直接运行。默认 FP16 与论文评测精度不同。

## 2026-12-31：12-25 多帧协议复核

- **固定提交：** [b32e0c0](https://github.com/primotion-ai/Yuheng/tree/b32e0c0e0a3c7bfa626131f63c00b6e34f75d6de)
- **核对范围：** README、example_inference.py、yuheng/inference.py、protocol_v2_1.py 与公开模型元数据；8 Python AST，7个原函数隔离断言实测通过。
- **开源范围：** v1与v2_1推理包，HF revision 05861ff8a84f8005cf9e3ed88df7337601a811fd 含 Yuheng2-800M/model.safetensors。官方README标3.41GB下载、BF161.62GiB常驻；资产许可不等同全仓许可，仓库无顶层LICENSE。
- **边界：** v2_1 从全历史均匀抽样，不是最近8帧滑窗；历史缓存会增长。严格JSON式标签未成功时宽松解析，缺失预测前向填充或0，带parse_fallback；默认只取浮点会丢失此标记。部署前应保留详情。没有本次新增模型精度、GPU或真机评测。
