# Movens-Live 官方代码

- **仓库：** [yediong/Movens-Live](https://github.com/yediong/Movens-Live)
- **核查：** 2026-12-23，代码提交 [a5268ec](https://github.com/yediong/Movens-Live/tree/a5268ec678457e0e5917b23286179d1b613353d1)
- **论文与项目：** [论文归档](../papers/movens-live-arxiv-2612-33213.md) · [项目页](../sites/movens-live.md)
- **数据：** [Movens-Duplex 公开标注与评测输入](../datasets/movens-duplex.md)
- **代码许可：** [Apache-2.0](https://github.com/yediong/Movens-Live/blob/a5268ec678457e0e5917b23286179d1b613353d1/LICENSE)，[NOTICE](https://github.com/yediong/Movens-Live/blob/a5268ec678457e0e5917b23286179d1b613353d1/NOTICE) 列 Psi0 和 Qwen2.5-Omni 的派生代码，预训练权重与外部资产各按其许可。
- **权重：** [公开推理包](https://huggingface.co/Tinghong-Ye66/Movens-Live/tree/c5770c51544b368d732a64976c076eca691f9573)含 `model.safetensors`、配置及初始状态，另需 Qwen2.5-Omni-3B 骨干。[清单](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/checkpoint.json)标为 inference-only，论文实验之后追加 3,925 步动作微调。[Qwen Research License](https://huggingface.co/Tinghong-Ye66/Movens-Live/blob/main/LICENSE)授权非商业研究或评估，商业使用须向许可方另行申请许可，分发有随附条款等义务。

## 运行入口与边界

| 功能 | README 入口和对应代码 |
|---|---|
| 文件回放推理 | `scripts/infer.py` 由 `runtime/media.py` 分包，调用 `runtime/policy.py::StreamingPolicy.step`。连续更新语义缓存，异步提交语音任务，生成 30 帧动作并返回前 20 帧。输出参考动作、合成语音及事件文件。 |
| 闭环仿真 | `scripts/sim2sim.py` 复用流式策略，`sim2sim/client.py` 启动 `sim2sim/worker.py` 与外部 SONIC 控制器，`observe` 取模拟姿态、`track` 送预测窗。控制器 50 Hz，MuJoCo 200 Hz，视频取自录制输入。 |
| 训练与评测 | `scripts/prepare_data.py` 复原训练张量；`torchrun … scripts/train.py --config configs/train.json` 启动训练。 `scripts/evaluate.py` 提供本地损失、对齐轨迹指标及基准动作质量封装。完整基准还使用 Bench 的输入调度、评估环境、评估器权重与语音判分。 |
| G1 真机 | README 把 Sim2Real 部署代码列为未发布。公开 Sim2Sim 依赖外部冻结 SONIC 和 G1 资产，经源码与官方运行说明核对。 |

官方运行环境为 Linux、Python 3.12、CUDA 12.6、Ampere 或更新的 NVIDIA GPU。公开训练示例为单机 8 GPU，论文附录 B.2 的原实验为 64 张 A100。这里核对发布文件、入口及核心调用，未运行 GPU 推理、训练或真机。
