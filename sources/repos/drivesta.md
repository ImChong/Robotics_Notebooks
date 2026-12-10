# DriveSTA：Rtwotwo/DriveSTA 官方开源实现

- **地址：** https://github.com/Rtwotwo/DriveSTA
- **论文：** https://arxiv.org/abs/2611.27515（官方 v1 PDF 全文已通读，方法和结果归档见 sources/papers/）
- **项目：** https://rtwotwo.github.io/DriveSTA/
- **资产入口：** https://huggingface.co/Rtwotwo/DriveSTA
- **许可：** Apache-2.0（主仓原始代码；third_party 与外部数据需分别查许可）
- **核对日期：** 2026-11-23；2026-11-26 补查 [固定提交 f89bcf9](https://github.com/Rtwotwo/DriveSTA/tree/f89bcf98233e417bb44e515302b712fec80d3c3d) 的资产下载器、兼容映射与发布清单
- **核对范围：** README、docs/CODE_STRUCTURE.md、INFERENCE.md、MINING.md、MODEL_CONFIGS.md、VALIDATION.md、navsim/planning/script/run_inference.py、navsim/agents/drivesta/drivesta_agent.py、navsim/agents/drivesta/drivesta_model.py；源码为静态阅读，未执行训练或评测。
- **通读：** 已完成

## 开源范围

| 内容 | 状态 | 核对入口 |
|---|---|---|
| 推理/评测 | **已开源** | `run_inference.py`、`scripts/evaluation/run_drivesta_pdm_score_evaluation.sh` |
| 训练与配置 | **已开源** | `scripts/training/train_drivesta.sh`、Hydra `training/*.yaml` |
| 轨迹挖掘/筛选 | **已开源** | `feedback/`、`docs/MINING.md` |
| 四种 profile | README 提供 | `base_proposal`、`base`、`scale_proposal`、`scale` |
| 模型权重与轨迹归档 | README 列出 | [已核对公开文件清单与路径映射](../models/drivesta-release-assets.md)，未下载大文件 |
| HUGSIM 全量复现 | **不包含在单一 NAVSIM v1 脚本里** | `docs/INFERENCE.md` 明确依赖独立 benchmark |

## 代码职责

- `navsim/planning/script/run_inference.py`：解析 profile / token，读取 Hydra checkpoint profile，建立 SceneLoader，调用 agent，写入 JSON。
- `navsim/agents/drivesta/drivesta_agent.py`：DriveSTAAgent 初始化、严格加载 checkpoint、FeatureBuilder、调用 DriveSTAModel、计算最终轨迹。
- `navsim/agents/drivesta/drivesta_model.py`：场景编码、轨迹候选生成、可选 JEPA + DiT 残差精修、ScoreDecoder 评分及 argmax 选择。
- `navsim/agents/drivesta/{encoders,decoders,losses}/`：DINOv2、JEPA、轨迹 / 评分头、训练目标。
- `feedback/src/drivesta_feedback/`：离线采样、评分与候选 bank 处理。

## 已核对的推理时序

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户
  participant CLI as run_inference.py
  participant Loader as SceneLoader
  participant Agent as DriveSTAAgent
  participant Model as DriveSTAModel
  participant Head as Trajectory + Score Decoders
  U->>CLI: --profile base --token SCENE_TOKEN
  CLI->>Agent: instantiate(cfg.agent) + initialize()
  CLI->>Loader: SceneFilter(num_history_frames=4, num_future_frames=0)
  Loader-->>CLI: get_agent_input_from_token(token)
  CLI->>Agent: compute_trajectory(agent_input)
  Agent->>Agent: FeatureBuilder.compute_features
  Agent->>Model: forward(features)
  Model->>Head: 候选生成 / 可选 JEPA+DiT 精修 / 评分
  Head-->>Model: 最优轨迹(8,3)
  Model-->>Agent: trajectory
  Agent-->>CLI: Trajectory
  CLI-->>U: outputs/prediction.json
```

> 此图是公开源码静态调用关系，**不是已经在本机成功执行的 trace**。八个位姿为自车系 `(x_m,y_m,heading_rad)`，0.5 秒间隔、4 秒时域。

## 官方复现入口

```bash
python scripts/download_assets.py --profiles base
export OPENSCENE_DATA_ROOT=/path/to/openscene
source scripts/environment.sh
python -m navsim.planning.script.run_inference --profile base --token SCENE_TOKEN --split test --device cuda --output outputs/prediction.json

bash scripts/training/train_drivesta.sh base_proposal
bash scripts/training/train_drivesta.sh base agent.checkpoint_path=/path/to/proposal_checkpoint.ckpt
GPUS_PER_NODE=1 bash scripts/evaluation/run_drivesta_pdm_score_evaluation.sh base
```

**发布文件名：** README 使用本地规范名（如 `base.ckpt`）；固定 Hub 版本使用旧名（如 `base_s2.ckpt`）。下载器利用 `navsim/common/compatibility/hub_files.json` 处理别名，并在写入前对大小和 SHA-256 校验。可加 `--plan` 先预览。

**依赖边界：** 官方 PDMS 还需要匹配的 NAVSIM 地图、metric cache 和日志；全量 NAVTEST 需 12,146 场景齐全。官方 VALIDATION.md 记录 2026-11-18 的发布验证，但**未重新跑整套训练或全基准**。

## 2026-12-10 发行核对

- 固定到 [a572c4e README](https://github.com/Rtwotwo/DriveSTA/blob/a572c4edd3e93082e9109b1ed13a53388b42197d/README.md#news) 核对 11 月 27 日 AlpaSim 和 29 日 308k 新实验公告。同页的 released profiles 仍为旧 103,263 / 232,672 配方；[固定 Hub 文件清单](https://huggingface.co/Rtwotwo/DriveSTA/tree/792e1a4c6f4be3beb1cdf40bd34342207b16782a/weights/Checkpoints) 未见新增 308k checkpoint。不可用旧 Scale 权重预期复现新公告分数。

## 对 wiki 的映射

- [DriveSTA](../../wiki/entities/paper-drivesta.md)
- [论文归档](../papers/drivesta_arxiv_2611_27515.md)
- [项目页](../sites/drivesta.md)
