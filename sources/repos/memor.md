# Memor 官方代码与权重

- **代码：** https://github.com/facebookresearch/memor
- **固定源码：** [035ac7397d6cd176cde1a9ffd467f276973e620d](https://github.com/facebookresearch/memor/tree/035ac7397d6cd176cde1a9ffd467f276973e620d)
- **权重：** https://huggingface.co/facebook/memor （API revision e931210ded4f88c8f167cb1b530d824f4c61ad8b，manual gated，需申请；未下载权重）
- **核对范围：** README 全文、pyproject、LICENSE 许可声明、源码结构、SceneMemory.extend、导航 API 及解码入口；其余实现未逐行审计。
- **通读：** 未完成

## 发布与工程证据

- v1.0 alpha 发布代码和 4 类解码（geometry、tracking、grounding、navigation）；当前不含新视角生成头、训练脚本、完整 TDX/Long Context/SLAM 评测套件。README roadmap 将其及小模型列为未来发布。FAIR Noncommercial Research License 同时约束源码和权重；2027 Q1 MIT 仅计划重许可源码，权重将维持非商业许可。
- [API](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/docs/api.md)、[模型](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/docs/model.md)、[内核](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/docs/kernels.md)、[安装](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/docs/installation.md)。
- [memory.py](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/memor/memory.py)：extend 校验统一分辨率、编码新增图像、后台追加记忆、保留视图特征并清除本 epoch 的 decoder 缓存。
- [workflows.py](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/memor/workflows.py)、[navigation.py](https://github.com/facebookresearch/memor/blob/035ac7397d6cd176cde1a9ffd467f276973e620d/memor/decoders/navigation.py)：navigate_scene 从 geometry 取内部无尺度 c2w 历史；有 history_poses 时传实际里程计对齐，否则用模型尺度；capture_times 严格递增且末尾 0，目标坐标系须显式区分 memor 与 current_camera。API 几何默认第一视角锚定、OpenCV 轴、单位米，导航原生内部 gauge 不自动等于机器人 map/base_link。
- Hugging Face 公共树文件元信息（无需获取权重）：核心 33,017,714,952 B，grounding 5,595,194,492 B，nav 3,586,549,376 B，track 2,391,657,584 B，四个共 44,591,116,404 B（约 41.53 GiB）。文件大小不是运行显存；未提交访问申请。
- 独立静态检查：从官方 test_no_private_deps.py 提取不依赖 torch/pytest 的原 AST 测试逻辑，检查 memor/ 和 scripts/ 共 54 个 Python 文件，全部通过；54 文件 compile 通过。环境缺少 PyTorch、权重受限，未运行端到端 CPU/GPU 推理或作者 benchmark。静态检查不能证明模型效果。

## Wiki 映射

- [Memor](../../wiki/entities/paper-memor.md)
