# DuoRT：官方代码、运行入口与仿真基准

- **原文：** [固定提交 41e234c](https://github.com/duort-project/duort/tree/41e234cf86e4cf1fb766496cbde446277389ead8) · [架构](https://github.com/duort-project/duort/blob/41e234cf86e4cf1fb766496cbde446277389ead8/docs/architecture.md) · [基准](https://github.com/duort-project/duort/blob/41e234cf86e4cf1fb766496cbde446277389ead8/benchmarks/README.md)
- **维护方／许可：** DuoRT Project；Apache-2.0，模型与权重另计。
- **核对时间：** 2026-12-04。
- **核对范围：** README、架构与基准说明、`duort/serve.py` 的观测与动作路径、[LingBot-VLA2 接入提交](https://github.com/duort-project/duort/commit/41e234cf86e4cf1fb766496cbde446277389ead8) 及其仿真结果。未逐一复核所有 GPU 内核、训练流程和所有日志。
- **通读：** 已完成
- **证据：** RTX 5090、未为动态环境重训的同一 pi05 权重、LIBERO-Dynamic 1,800 回合。DuoRT 1,097/1,800、38.5 ms mean（P50 38.2、P99 46.1 ms），OpenPI JAX Async 1,041/1,800、60.0 ms mean；执行前缀分别为 5 和 4 个 20 Hz 步。未进行 GPU 或硬件复跑。
- **映射：** [DuoRT](../../wiki/entities/duort.md)
