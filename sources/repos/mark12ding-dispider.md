# Mark12Ding/Dispider

> 来源归档（repo）

- **代码：** <https://github.com/Mark12Ding/Dispider>
- **核对快照：** [`803f6b4`](https://github.com/Mark12Ding/Dispider/tree/803f6b4f0b724f86b2a6922439558cf761d98c2c)
- **开放状态：** 已开源解耦感知/决策/反应流式推理接口、KV Cache 决策缓存适配层与 StreamingBench / OVO-Bench 评测脚本。
- **核对范围：** `stream_inference.py`、`inference.py`、`dispider/streaming/{session.py,dispider_adapter.py,kv_backend.py}`、`dispider/model/{perception.py,decision.py,reaction.py}`。
- **通读：** 已完成

## 核心入口与模块

- 流式推理入口：`stream_inference.py:main()` → `run()` 初始化 `dispider_adapter` 与 `StreamingSession`（维护带决策 KV Cache 的感知/决策/反应异步管线），按固定时间窗送入帧块并执行 `Perception`（SigLip + CLIP + Qwen2-1.5B）、`Decision`（二分类触发）及异步 `Reaction`（Qwen2-7B 历史片段检索与 `<SILENT>` 过滤），输出实时事件流 `StreamingEvent`。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-ego-146-dispider-enabling-video-llms-with-active-real-ti.md`](../../wiki/entities/paper-sa-ego-146-dispider-enabling-video-llms-with-active-real-ti.md)
