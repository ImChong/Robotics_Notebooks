# x-as-policies 官方源码 / X-Harness Reference Implementation

- **仓库：** [google-research/x-as-policies](https://github.com/google-research/x-as-policies/tree/29737ac01459f2101ffd262fbf590317013e798e)
- **版本：** `29737ac01459f2101ffd262fbf590317013e798e`；2026-12-03 核对。
- **许可：** [Apache-2.0（软件）](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/LICENSE)；第三方资源见 [THIRD_PARTY_NOTICES](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/THIRD_PARTY_NOTICES.md)。
- **论文：** [arXiv v1 全文归档](../papers/x_harness_arxiv_2611_34778.md)
- **项目页：** [官方站点归档](../sites/x_harness.md)
- **公开数据：** [论文汇总表 JSON](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/results/paper_tables.json) 与仓库内的部分任务规格。不是逐回合记录。

## 验证入口和范围

- [README 快速开始](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/README.md#quickstart-60-seconds--cpu-only) 用 `xharness run --program ...` 运行 CPU mock，自带对照策略和闭环参考策略，可通过 `--replay` 输出 HTML。
- [runner.py](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/x_harness/harness/runner.py) 执行 episode 循环，[contract.py](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/x_harness/program/contract.py) 定义三方法接口及动作结构校验，[rescue.py](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/x_harness/harness/rescue.py) 实现按触发接管及交还。
- [开放范围](https://github.com/google-research/x-as-policies/blob/29737ac01459f2101ffd262fbf590317013e798e/docs/results.md#scope-and-limitations)：发布参考框架、示例、部分任务表、外部适配器、YAM 客户端；完整的论文逐回合日志、评测用程序档案、权重、外部仿真器、YAM 硬件桥与策略服务未随代码发布。
- **本地 CPU smoke：** `button_unmask_swap` 默认训练种子 1000–1009，纯策略 0/10、闭环参考程序 10/10，并成功生成 HTML 回放。未调用云端 VLM、外部仿真器或真机。
