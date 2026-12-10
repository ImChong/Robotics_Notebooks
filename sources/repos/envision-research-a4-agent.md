# EnVision-Research/A4-Agent

- **URL：** <https://github.com/EnVision-Research/A4-Agent>
- **通读：** 已完成
- **核对范围：** 通读 `EnVision-Research/A4-Agent@cb83d39f` 的 `README.md` 与 `inference/agent.py`（Dreamer `QwenImageEditPlusPipeline` 交互想象、Thinker MLLM `generate_response`、`spotter_detection` Rex-Omni 框点检测与 `spotter_segmentation` SAM2 掩码输出）。

## 运行入口核对

- **提交及入口：** [`EnVision-Research/A4-Agent@cb83d39f`](https://github.com/EnVision-Research/A4-Agent/tree/cb83d39f8dbe30896b2e42eb27debf724bf8a7f1) · [`inference/agent.py`](https://github.com/EnVision-Research/A4-Agent/blob/cb83d39f8dbe30896b2e42eb27debf724bf8a7f1/inference/agent.py)、[`demo/demo.py`](https://github.com/EnVision-Research/A4-Agent/blob/cb83d39f8dbe30896b2e42eb27debf724bf8a7f1/demo/demo.py)
- **核对结果：** `inference/agent.py` 顺序执行 Dreamer（可选调用 `QwenImageEditPlusPipeline` 生成交互图）、Thinker（调用 MLLM 解析部件名称与 `post_process`）和 Spotter（`RexOmniWrapper` 预测框/点提示 + `SAM2ImagePredictor` 生成最终 `mask.png`）。
- **对应条目：** [A4-Agent](../../wiki/entities/paper-aff-2512-14442-a4-agent-an-agentic-framework-for-zero-shot-affordance-r.md)
