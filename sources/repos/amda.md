# AMDA · CUDA-compatible compute stack for AMD GPUs

- **类型：** 官方代码与文档
- **主仓库：** [cleett/amda](https://github.com/cleett/amda)，Apache-2.0 核心
- **版本：** [735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea](https://github.com/cleett/amda/tree/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea)
- **核对范围：** 官方 README、架构与开放边界文档、硬件测试指南、基准表及 M9/M10 对应测试口径；静态对照 `scripts/amda-run`、`amda-cuda/src/driver.rs`、`amda-runtime/src/module.rs` 与 KFD 提交入口。不代表阅读全文级别审计全部源码或独立复跑。
- **通读：** 已完成

## 一手资料

- [架构及分层](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/ARCHITECTURE.md)：用户态兼容层、代码对象、编译、运行时与 HAL。
- [基准报告](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/BENCHMARKS.md)：区分 Mock、单卡、八卡；对照条目中存在性能倒挂，不按单一倍率摘要。
- [M9 八卡](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) 与 [M10 单卡](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/hardware_reports/gfx942-20261217-m10-1x.md)：集体通信、数据并行及单卡框架服务是不同实验。
- [开放核心范围](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/OPEN_CORE.md)：本仓库未包含对外描述的跨节点商业模块。

**对 wiki 的映射：** [AMDA 独立项目节点](../../wiki/entities/amda.md)
