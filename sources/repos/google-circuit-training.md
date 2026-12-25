# google-research/circuit_training — AlphaChip 官方源码

- **类型：** 作者原始资料
- **链接：** <https://github.com/google-research/circuit_training>
- **发布：** 当前核对 HEAD c417a3a13f40867b649c719c03daaf1b39a909bc，2026-02-11
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** README 全文、LICENSE、docs/ARIANE.md、PRETRAINING.md、PLACEMENT_COST.md、NETLIST_FORMAT.md 与 tools/README.md，训练/采集/reverb/eval/model/environment/placement client 核心 Python 文件；静态检查，未运行。

## 关键事实与边界

- Apache-2.0 源码，TF-Agents/TensorFlow 2.x + Reverb；Linux Python≥3.9，推荐 Docker。需要另行下载可执行 placement_cost 二进制 plc_wrapper_main，DREAMPlace 依赖版本亦需准备；不可等同全部依赖源码开放。hMETIS/商用签核单独授权。
- 20 TPU blocks 预训练压缩包 README 链接 `https://storage.googleapis.com/rl-infra-public/circuit-training/tpu_checkpoint_20240815.tar.gz`，加载使用 `--policy_checkpoint_dir` 与 `--policy_saved_model_dir`；本次未完整下载权重。
- `docs/ARIANE.md` 公开四过程实例：ppo_reverb_server，train_ppo，ppo_collect，eval。train_ppo 构造静态特征/actor/value 模型并尝试载入 checkpoint，train_ppo_lib 从 Reverb 读取按 netlist 分组轨迹，PPO learner 更新、清缓冲并发布新变量。collect_lib 每episode后更新变量；CircuitEnv.step 处理可行网格 macro 动作，末端调用 FD/DREAMPlace，返回负 proxy cost；不可行动可能提前结束并惩罚。源码 cost_info_function 缺省 wirelength/density/congestion=1/1/0.5，区别 Nature 主文超参1/0.01/0.01；配置可能覆盖。
- 公开文档 scratch Ariane 3 seed×3，mean 0.1013/0.9174/0.5502，对比历史预训练8 seed mean 0.1198/0.9718/0.5729；代码升级及 seed 条件不同，不能据此否定预训练。README 的预训练权重已释出章节与旧 Results 声称无法分享原权重的段落存在版本差异。

## 知识节点

- [对应独立详情](../../wiki/entities/paper-alphachip.md)
