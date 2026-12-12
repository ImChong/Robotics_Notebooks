# kimodo.cpp：固定源码文档核对

- **类型：** repo
- **固定原文：** <https://github.com/localai-org/kimodo.cpp/blob/75ed52d2d3ec767a9bac79d11060b65d99f61a89/README.md>
- **C ABI：** <https://github.com/localai-org/kimodo.cpp/blob/75ed52d2d3ec767a9bac79d11060b65d99f61a89/include/kimodo/kimodo_capi.h>
- **核对范围：** README（状态、构建、C ABI、演示、量化、权重许可）及公开 C ABI 声明与仓库许可。
- **通读：** 已完成

文本调用 `kimodo_generate` 与 4096 个 F32 预计算值调用 `kimodo_generate_embedding` 分开；返回局部 XYZW 和 root 平移，须查询真实关节数。SOMA 输出的 30 关节不是展示用的 77 关节；不输出真机控制。默认 Q8_0 是文本编码器量化，不是运动去噪网络量化。README 的 Go 演示复用已载入的 worker，不能据此推断所有 C ABI 调用都会保留两套权重。本次仅静态核对，未构建或复跑公开基准。
