# AsyncRUA 官方源码归档

- **原文：** [GitHub](https://github.com/SuhZhang/AsyncRUA)
- **代码：** https://github.com/SuhZhang/AsyncRUA
- **许可证：** MIT
- **版本：** [78eee8fa2cf13548dae8ef3e6adc936ae2a029d0e8dca3927c982bd12794c4f7](https://github.com/SuhZhang/AsyncRUA/tree/master)
- **核对范围：** README、evaluate.py、asyncrua/schedules.py、command_correction.py、controller.py、native_rua.py、motion_blending.py、speculative_forecasting.py、draft_reuse.py、libero.py 与 Fast adapter 运行接口；仅静态源码核查。
- **通读：** 已完成
- **对应节点：** [AsyncRUA](../../wiki/entities/paper-async-rua.md)

schedules.SyncRUA.run 首先调用 correct_command，以测得时长建立逻辑时钟；AsyncRUA 追加 forecast_command。execute_turn 把预测、制动和 blending 事件传给模拟器；超过 TIMING_LIMIT_MS=2000 禁用对应部分，仍统计等待。不是简单 Python 并发线程或硬件实时执行。20 Hz 是模拟控制节拍，不是模型推理频率。公开训练权重来自 SPAR 项目，未在本地加载 GPU 权重。
