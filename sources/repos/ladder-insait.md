# LADDER 官方评测仓库

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/insait-institute/ladder>
- **核查版本：** [0cdc3f2](https://github.com/insait-institute/ladder/tree/0cdc3f25bba9a7c64d16ac0282149f404a1662ac)，2026-12-02 核对。
- **论文：** [arXiv:2610.18053v1](https://arxiv.org/abs/2610.18053v1) · [论文归档](../papers/ladder_arxiv_2610_18053.md)。
- **项目页：** [ladderrobotics.ai/research](https://ladderrobotics.ai/research) · [站点归档](../sites/ladder-project.md)。
- **开放情况：** 三个仿真套件、编排／策略适配器、评测入口、Dashboard 和榜单工具已公开；仓库与 [Bridge 权重](https://huggingface.co/INSAIT-Institute/LADDER-Bridge-Policy) 为 MIT。回合日志／视频和离线 VLM 基准卡片标 CC BY 4.0；RoboLab-Long 视频涉及 CC BY-NC-SA 4.0 的上游资产，其他第三方组件按各自许可。
- **数据清单：** [评测回合卡](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Evaluation-Episodes) 针对论文主表列出 1,450 个任务运行、20,240 个日志／视频回合，另有脚本策略示例及附加真机记录。不要把主表数量等同于当前整库的 Parquet 总行数。[离线基准](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Offline-VLM-Benchmark) 含 145 个场景样例、562 个标注帧，用于只评估编排判断。
- **知识节点：** [LADDER](../../wiki/entities/paper-ladder-long-horizon-benchmark.md)。

## 运行入口核对

- `scripts/eval.sh` 将套件名、方法名与任务集映射成配置，再分派给 `vlam_simpler_bridge.sh`、`vlam_robot_arena.sh` 或 `vlam_robolab.sh`。低层配置在 WidowX 两套件取 Bridge、在 RoboLab 取 π0.5；调用托管 VLM 的方法需配置相应端点与凭据。
- 对 SimplerEnv-Long，`ladder/components/inference/models/vlams/scripts/vlam_simpler_bridge.sh` 通过 Bazel 生成 `simpler_server.sh`、`run_model.sh` 及批量推理脚本；启动仿真 ZMQ 服务，再启动模型客户端，评测记录落到输出目录，外层入口检查每项任务的 `results.yaml` 是否包含成功字段。这是已核对的 SimplerEnv 分支，不假定另两个套件的拓扑相同。
- 已运行 `bash -n scripts/eval.sh` 与 `bash scripts/eval.sh --help` 的 CPU 入口检查；未下载权重，未启动模拟器、调用模型 API、提交作者榜单或执行真机试验。
