# Native-RUA 官方实现

- **类型：** repo
- **代码：** https://github.com/WZDTHU/NativeRUA
- **权重：** https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo
- **核对日期：** 2026-12-22
- **核对范围：** 固定提交 f312c495556b435a68de48949a8e689631d53d8e，通读 README、架构文档、脚本指南，以及 harness/episode.py、core/agent/loop.py 中的运行通路；模型/数据入口来自仓库发布表，未下载权重或运行真机。
- **通读：** 已完成

评测脚本将任务配置传至 nativerua.harness.run；HarnessEpisode 包装模型循环和持久 Python worker。AgentLoop 逐次消费模型回复和工具回执，并应用轮次与时间预算。RoboDojo 的 pure RGB 适配器是独立通路；物理工作站须另按其适配器与标定部署。

- [论文归档](../../sources/papers/native-rua-arxiv-2612-28879.md)
- [详情节点](../../wiki/entities/paper-native-rua.md)

## 2027-01-01 更新核验

- 固定更新：[cc9cff4666ac92cae48524c926787bf01a4542c0](https://github.com/WZDTHU/NativeRUA/tree/cc9cff4666ac92cae48524c926787bf01a4542c0)，2027-01-01 18:08（UTC+8）。相比旧版 f312c49 新增实时 Harness、独立公开 replay、RL Eq.19/Table 9 实现对齐；arXiv 仍 v1，不重新声称新论文。
- [模型合集](https://huggingface.co/collections/Good-Fellow/nativerua) API 5 个可访问 non-gated 条目（CPT、Libero、RoboDojo、RoboTwin、数据）。[数据](https://huggingface.co/datasets/Good-Fellow/NativeRUA-Dataset) revision 0f933e34524e2abf808e5f7d01ebe6f89c0378fe，Apache-2.0；14 个 tar/tar.gz 的 API 文件大小总和 31,548,927,889 B（约 29.38 GiB），未下全量；模型/数据不同资源条款各自核对。
- [实时指南](https://github.com/WZDTHU/NativeRUA/blob/cc9cff4666ac92cae48524c926787bf01a4542c0/scripts/robodojo_realtime/README.md)：四卡 RTX 5090 TP4 FP8、MTP3、异步调度及缓存，峰值 516–572 tok/s；单卡 BF16 无 MTP/prefix cache 基线 91–92 tok/s；基于离线计算耗时推进 25Hz 世界，不代表机器人直接 25Hz 接收语言模型指令。实际回复通过 AgentLoop.on_model_reply → session.spend_realtime_wait → realtime_spend RPC → backend 同步物理帧、清传感缓存、读状态；若已结束，不执行迟到工具。MTP 提案由目标模型验证，FP8 改变量化精度，不能把投机解码的目标分布一致性直接等同原 BF16 逐 token 一致。
- [RL 实现](https://github.com/WZDTHU/NativeRUA/blob/cc9cff4666ac92cae48524c926787bf01a4542c0/projects/rl/README.md)：默认 drgrpo 按组中心化而不除标准差、零方差组过滤、Turn 0 无负梯度（含单轮失败），对任务/可选组约束加权负优势与正优势之比，保存 raw/post guardrail。可配置 Schulman k3 KL、SFT anchor CE、reasoning token weight，RoboDojo 最终 checkpoint 为 balanced RSFT weight soup，不是直接等同 LIBERO/RoboTwin 的 RL 设置。默认启动 KL/SFT anchor 权重0，必须明确 recipe 参数。选跑官方 test_rl_audit 5 项（3 pass，2 因无 PyTorch skip），未运行训练、实时仿真和真机。
- 本地下载下列 3 个公开 results.jsonl（固定 revisions），逐行重算 ID 无重复；未下载所有图像与轨迹：

| 数据 | 固定 revision | 重算 |
|---|---|---|
| [LIBERO](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-libero-eval-results) | 4ed5001bbb59404ec51ec8ff6cdd121a32b9437e | 1895/2000=94.75%，unseen 0–9 376/400=94.0% |
| [RoboDojo](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-robodojo-eval-results) | 816638bb4afd85d5fbbda2127d93aae8a3a9e491 | 983/2100=46.81%，平均进度55.53%，261 time_limit |
| [RoboDojo Real-time](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-robodojo-realtime-eval-results) | 211a45c5b047ca7c77712aa313811125b00aeb26 | 93/250=37.2%，平均进度42.84%；make_kong 50/50、tic-tac-toe 32/50、imitate 11/50、两个传送带0/50 |

注意论文评测 6300回合五维宏平均 51.3%，逐回合 3155/6300=50.08%；后来的 2100 回合单种子 rerun 宏平均47.3%、微平均46.8%，涉及不同评分提交、URDF 合规与超时。另一个实时赛道五个动态任务，不能用 37.2% 与 51.3% 的差当作纯实时性损失。
