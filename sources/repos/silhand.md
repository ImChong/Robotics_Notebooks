# leiyaocui/SilHand 官方仓库

- **原文：** [GitHub](https://github.com/leiyaocui/SilHand)
- **论文：** https://arxiv.org/abs/2611.16339
- **项目主页：** https://silhand26.github.io/
- **权重：** [pretrained_weight/silhand.pth](https://github.com/leiyaocui/SilHand/blob/main/pretrained_weight/silhand.pth)
- **数据：** https://huggingface.co/datasets/Leiyao-Cui/SilHand
- **核对日期：** 2026-12-22。
- **核对范围：** main 的公开文件树（tree 5172504f7605e80cdf1bb65015fa5b3eb0fdd636）、README、infer.py、推理/模型/数据/手部配置、AMANOObjectDatamodule、packed 数据访问、SilHand.forward、相机、体素提升、规范化解码、形状投影和评估关键路径。未下载或运行模型权重、MANO 或 11.9 GB 数据。
- **通读：** 已完成
- **开放状态：** 右手 checkpoint 与 Clean 基准推理已发布；未列完整训练代码；README 需要另行接受 MANO 协议；仓库顶层未列 LICENSE，不能认定开源许可。
- **对应节点：** [SilHand](../../wiki/entities/paper-silhand.md)

## 入口与数据流

- `infer.py` 的 `main` 经 Hydra 加载配置，校验 CUDA、精度、右手和 MANO 资产，严格加载 checkpoint，再调用 `main_test_infer`。
- `config/infer.yaml` 默认 BF16 mixed、compile_model=true、batch_size=32。不能以仅 CPU 环境替代 CUDA/DRTK 评估。
- `datamodule/amano_object_data_module.py` 的 `postprocess` 按样本渲染参考手掩码及物体深度并裁切输入。缺失视角填充到固定槽位但有有效位；crop 更新内参。
- `model/silhand/silhand.py` 对掩码、相机参数及有效视角运行前向，输出姿态、形状、全局位姿；`infer.py` 使用 AMANO 获取世界坐标顶点、关节和面。
- `util/evaluation_utils.py` 输出六个误差（世界系、腕部对齐、Procrustes 对齐，顶点与关节各三），单位 mm。结果为每样本 metrics.csv、汇总 metrics.json，记录是否处理完整测试集。
