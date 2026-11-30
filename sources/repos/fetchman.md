# FetchMan（omarrayyann/FetchMan）

- **官方来源：** [代码与 README](https://github.com/omarrayyann/FetchMan/tree/e2fbd7772952a4ab7e8c240fe5ad8276b543c736) · [项目页](https://orayyan.com/fetchman.html) · [论文 v2](https://arxiv.org/abs/2608.17027v2)
- **维护：** Omar Rayyan 等（UCLA / Ai2 / UW）
- **入库／再核：** 2026-08-25／2026-11-30。占位 README 已更新为公开代码、数据、有权重的仿真复现入口。
- **代码许可：** 固定提交有部分子目录第三方许可，但未见项目根级 LICENSE；不把「可查阅」解释为整仓具有已授权的开源许可。
- **权重：** [作者模型库](https://huggingface.co/omarrayyann/fetchman/tree/d00b8295c616e1c9eba22f21182269906ceb6c71) 元数据确认公开非门控，`bowls_bc`、`bowls_rl`、`all_bc`、`all_rl` 各有 checkpoint、配置及统计；未标权重许可。
- **数据：** [Ai2 数据卡](https://huggingface.co/datasets/allenai/fetchman-data) 列 352,696 episodes、约 5,201 万帧、902 个指令、10 fps，双相机与本体/动作，LeRobot v3.0；标注 ODC-BY 1.0。数据卡估计约 510 GB；不等同于论文中的 15 万单碗训练集合。未下载完整数据或权重。

## 可核对的仿真入口

| 环节 | 源码 | 核对要点 |
|---|---|---|
| 采集与合并 | `molmospaces/scripts/collect_parallel.sh`、`main.py`、`merge_datasets.py` | 按场景和任务并行产生 LeRobot 数据分片并合并 |
| BC | `train/main.py` | LeRobot 数据、验证划分、仿真评估回调与 checkpoint |
| 后训练 | `rl/main.py`、`rl/rollouts.py`、`rl/flow_sde.py` | 同组任务、逐步 SDE 概率、组内优势、双裁剪与可选参考 KL；README 示例 10 个采样网格点，不自动等同论文 v2 超参 |
| 固定 reset 评测 | `benchmark/main.py`、`rl/evaluate.py`、`download_scenes.py` | 权重和场景资产须分别准备；冻结 JSONL 初态，默认重复 3 遍且每遍 seed 不同，不注入逐步 SDE 噪声，输出逐条及总体成功率 |

静态解析上述主要 Python 入口，确认 `bowls.jsonl` 100 条/10 场景、`all.jsonl` 450 条/174 场景；例子另有 `bowl_pick.jsonl` 200 条/1 场景，不将其混作论文基准。公开 README 给 `bowls` 62% → 79%，`all` 29% → 42%。未加载 checkpoint、执行仿真 rollout 或验证真机部署。

- [FetchMan 现有知识页](../../wiki/entities/paper-fetchman.md)
