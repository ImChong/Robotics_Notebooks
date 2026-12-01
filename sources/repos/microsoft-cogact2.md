# microsoft/cogact2 官方源码归档

- **代码：** https://github.com/microsoft/cogact2
- **项目页：** https://microsoft.github.io/CogACT2/
- **论文：** https://arxiv.org/abs/2611.37948v1
- **核对版本：** `4e9eb22462f8b439e37fad4c4eafd1bcbb182527`，2026-12-01 核对
- **许可：** 源码 MIT，第三方组件各自授权；模型卡及上游数据分别核对

## 核对结果

- `pyproject.toml` 将 `cogact-infer` 映射到 `cogact.inference.serve:main`；服务校验并加载权重，再由 `/infer` 解码观测。 `CogACTService.step` 调用 CogACT2 的 `predict_action_batch`，在流匹配头采样后还原成机器人动作结果。
- `benchmarks/libero/protocol.py` 定义公开评测动作块 16 步，默认执行前 8 步再规划；这是公开评测协议，不是作者通用预训练动作块长度。
- [权重集合](https://huggingface.co/collections/microsoft/cogact2) 列出 LIBERO、RoboTwin（Clean、CleanRandom）和 RoboDojo 微调权重。预训练权重、微调代码、ImageAct 代码和数据及标定脚本/数据仍待发布。本次仅静态核查，不声称运行 GPU 推理或复现结果。

- [论文归档](../papers/cogact2-arxiv-2611-37948.md) · [项目页归档](../sites/cogact2.md) · [CogACT2 详情](../../wiki/entities/paper-cogact2.md)
