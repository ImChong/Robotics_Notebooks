# EmbodiedPerf 官方实现

- **类型：** repo
- **链接：** https://github.com/wan-research-group/EmbodiedPerf
- **版本：** `54139171832c7174e106e8efa899f7760d1d4bc5`（2026-12-26 查询）；Git tree 111 项
- **许可证：** MIT；Python 包 0.2.0，Python >=3.8，core 需 Python >=3.9/C++17，CUDA toolkit 用于真实构建
- **项目：** https://wan-research-group.github.io/EmbodiedPerf/
- **论文：** https://arxiv.org/abs/2612.40954
- **核对范围：** 官方 README、LICENSE、pyproject、minimal_control、hf/control.py、_report.py 的 percentile、Policy Backbone README/core 文档、runtime.py、optimizer/plan.py 和 test_plan.py；实际 CPU-only 编译器测试和分离的 scheduler 计时。未安装完整 SDK、未运行 native telemetry/GPU/真实模型/机器人。
- **映射：** [实体](../../wiki/entities/paper-embodiedperf.md)、[论文](../papers/embodiedperf_arxiv_2612_40954.md)、[项目页](../sites/embodiedperf.md)

## 可运行范围
- `python examples/minimal_control.py --output run/minimal-control` 默认 cpu、250 releases、50 Hz；周期 tick 每 100 拍 slot%100==50 休眠45ms，其余2ms。实际 `profile_control` 使用 `record_workers` 与 hardware collector，再执行 `run_periodic`，产出 summary.json、requests.csv。
- `run_periodic` 使用 perf_counter_ns 单调时钟，绝对释放时间，若 now > release+period 则跳过，顺序 update 和可选 wait_for_output；ControlTrace.summary 对完成请求计算 dispatch→complete 及 release→complete 的 percentile，completed_deadline_misses 是严格 > period 的完成项。此时 `on_time=(completed-completed_deadline_misses)/scheduled` 仅指输出可用，未核实输出正确性或执行生效。
- `optimizer/plan.py` lower 验证地址、buffer overlap、唯一 producer、依赖与拓扑顺序；compile_region 调用 runtime.Plan，外部 H2D → graph stages → D2H，native `pb_run` 执行，最终 event 等待。每个 Plan 一个 fixed-address slot；多并发需独立 buffers/contexts；stage_waits 用于机制对照；stream priority 和 MPS 由 adapter 初始化，core 不创建 daemon、不改电源/clock、不截获 CUDA。
- [Policy Backbone](https://github.com/wan-research-group/EmbodiedPerf/tree/54139171832c7174e106e8efa899f7760d1d4bc5/policy_backbone) 只开放 backend-independent core，具体 benchmark policy adapter 不附带；独立 profiler patches 不是完整 Backbone 部署。
- 复现测试：把固定提交的 `optimizer/plan.py`、`optimizer/test_plan.py` 等原始文件置于隔离目录，`python3 -m unittest optimizer.test_plan -v` 16/16 PASS，包括 SONIC slice 边界与依赖排序。未跑真实 CUDA。
- 实测 **仅隔离提取官方 run_periodic、ControlTrace、percentiles、minimal_control.update 原函数**（AST 直接编译，未修改函数体；不运行 profile_control/telemetry），云 CPU 250 拍，248 completed、2 skipped、2 completed late；response P50 2.936ms/P99 8.253ms，service P99 5.011ms，246/250=98.4% 按时完成。wall-clock 有抖动，非承诺数值；不代表机器人或 GPU 结果。理想时钟单独例子：t=1000ms 开始45ms 更新，t=1020 release 被跳过，t=1040 release 在1045开始/1047结束。其余2ms 时，完成请求 P99 7ms 但仍有4拍未按时，不能只看 P99。
