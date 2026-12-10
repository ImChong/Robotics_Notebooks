# pyplcopen / plcopen 运动控制内核 一手资料

> 来源归档（repo / 官方文档）

- **标题：** pyplcopen / plcopen 运动控制内核
- **类型：** repo
- **链接：** <https://github.com/lusipad/plcopen>
- **核对快照：** [`a0a1c47`](https://github.com/lusipad/plcopen/tree/a0a1c4749d80402ed9ad0ee99907d5771d84e9bf)（对应发布版本 `v0.22.0`）
- **入库日期：** 2026-11-03
- **线索来源：** [wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md](../blogs/wechat_qt_adventure_cpp_motion_control_libs_2026-11-02.md)
- **许可（核查）：** Apache-2.0（`LICENSE`：Apache License 2.0）
- **核对范围：** `README.md`、`STATUS.md`、`core/{otg,axis,fb,st,exec,stream}`、`python/{pyplcopen.cpp,plcopen_lsp/}`、`tools/plcopen_trace.py`。
- **通读：** 已完成
- **沉淀到 wiki：** [`wiki/entities/plcopen-pyplcopen.md`](../../wiki/entities/plcopen-pyplcopen.md)

## 一手描述（README / 源码核对）

`core/` 提供 C++17 header-only 运动控制内核：时间最优 OTG（`core/otg/time_optimal.h`）、轴与组状态机（`core/axis/`）、PLCopen 功能块（`core/fb/`）及 IEC 61131-3 ST 编译器与确定性字节码 VM（`core/st/{compile.h,vm.h}`）；`python/pyplcopen.cpp` 通过 pybind11 暴露 `AxisSim`、`JointStreamSim`、`LanguageDocument` 与 `CycleConfig` 供仿真测试调用。
