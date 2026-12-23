# ZDTaichu5.1-4B 官方训练与执行源码

- **类型：** repo
- **发布方：** Taichu-AI / ZDTaichu Team
- **链接：** <https://github.com/Taichu-AI/ZDTaichu5.1-4B>
- **固定提交：** [1bba98b](https://github.com/Taichu-AI/ZDTaichu5.1-4B/tree/1bba98b1bf19a746be181d2bf07526f4480403b7)
- **项目页：** [官方博客](../sites/zdtaichu-5-1-4b.md)
- **核对范围：** 根 README 的架构、评测、部署声明、资产与推理入口；harness README、PyRUA-Lean evaluation README 和 run_eval.py 主流程与聚合、play.py、openai_runtime.py 与 arms.py 的工具调用链、RoboDojo README、train/README 的 SFT/RL 入口、SFT PUBLIC_RELEASE 与模型指南、RL README 与 reward-policy；文件树核对 Real 目录只有 .gitkeep。静态阅读项目相关核心接口与文档，未通读整个 vendored 通用框架、未下载多 GB 权重或启动训练。
- **通读：** 已完成
- **入库日期：** 2026-12-22
- **复核日期：** 2026-12-23

公开 PyRUA-Lean 基于 e8a85df；固定 700 episode 清单，`run_eval.py` 以 subprocess 调用 pyrualean play 并按全清单/有效结果分别汇总成功率。RoboDojo 使用独立 RoboHarness 入口、固定布局哈希，原始真机脚本未发布。SFT 用 MS-SWIFT/mcore-bridge；RL 用 verl/NVIDIA Megatron Bridge/vLLM，分别启动 LIBERO/RoboTwin。当前 RL 文档明确奖励目标改版、原混合环境训练已移除，CPU 测试不等于 GPU 训练可复现。代码 Apache-2.0，模型与数据许可单独核对。

`evaluation/run_eval.py --benchmark libero-pro --primitives full|no-vla --plan` 两种配置的计划模式均生成 200 回合。树中另有 `libero-pro-800.jsonl`，可经 `--manifest` 选用。RoboDojo 的 `run_robodojo.sh` 使用独立 RoboHarness 和固定 seed-2 布局，资产快照为 `35efbc7dedfdbeeb6e95fb749bd885d73d483e41`。这次验证仅运行 LIBERO-PRO 的计划模式。

源码的 Apache-2.0 许可见根 LICENSE。PyRUA-Lean、RoboHarness、MS-SWIFT、verl 各自保留 LICENSE。PyRUA-Lean 的 NOTICE 指出外部 [RPent](https://github.com/RLinf/RPent) 为 Apache-2.0，仿真服务及冻结 VLA、感知权重需另行准备。
