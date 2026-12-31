# LiveRUA 官方源码

- **仓库：** https://github.com/boss-server-ops/LiveRUA
- **固定提交：** [76f9467](https://github.com/boss-server-ops/LiveRUA/tree/76f9467f95338a60a7f0949259410b0d5373cf0b)
- **核对范围：** README、src/liverua/observer.py、interruptible.py、LIBERO runner、硬件适配接口、配置与文档；26个 Python 文件 AST；官方 CPU pytest 46/46 实测通过（1个依赖弃用提示）。
- **通读：** 已完成
- **开放范围：** Apache-2.0，监控 LoRA [HF](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA) 有 adapter_config 与 adapter_model、需要另装基座与 Fast-RUA rua_harness。论文异步架构与具体仿真包装不同：interruptible_follow 在指定步或事件时调用 observer.observe，不能把所有代码路径当无阻塞硬实时；可选 planner_proxy 未用于报告评测。未运行模型或真机。
- **对 wiki 的映射：** [LiveRUA](../../wiki/entities/paper-live-rua.md)
