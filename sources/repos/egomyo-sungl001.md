# SunGL001/EgoMyo 官方代码仓库核查

- **类型：** repo（官方开源代码）
- **仓库：** <https://github.com/SunGL001/EgoMyo>
- **默认分支 / 最近推送：** `main` / `2026-11-26T03:37:03Z`
- **许可证：** GitHub API 未声明 LICENSE（`license: null`），使用前需在仓库确认授权条款。
- **数据集：** <https://huggingface.co/datasets/long2333/EgoMyo>（公开 100 hand packages / 33,989 trials，含 `release.json` SHA-256 校验）
- **核对范围：** 阅读仓库 `README.md`、根目录结构、`myobridge/model.py`（`MyoBridge` / `PoolRouting` / `build_model`）、`scripts/train.py` 与 `scripts/evaluate.py` 入口及参数契约；未在本地下载完整数据集或运行 GPU 训练。
- **通读：** 已完成

## 核心模块与实际运行入口

| 文件 / 目录 | 作用与关键入口 |
|---|---|
| `scripts/download_dataset.py` | 从 Hugging Face 下载 EgoMyo 压缩包与元数据（`metadata/membership.json`、`splits.json`、`release.json`） |
| `scripts/prepare_targets.py` | 将原始录制转为对齐目标（`targets/<trial_id>.npz`、`frame-map.json`、`anatomical_partition.npz`） |
| `scripts/prepare_mano.py` | 将用户自行获授权取得的 `MANO_RIGHT.pkl` 转为 `assets/mano_buffers.npz` |
| `scripts/extract_wilor_from_video.py` | 使用外部 WiLoR 检出与冻结骨干提取 `[frames, 13, 1280]` token（可选 DINOv2 `[frames, 34, 768]`） |
| `scripts/compute_normalization.py` | 仅基于 `TRAIN` 划分计算 sEMG 归一化参数（`normalization-<protocol>.json`） |
| `scripts/validate_dataset.py` | 校验数据完整性与归一化文件 |
| `scripts/train.py` | 固定 epoch 训练入口（`--protocol cross_trial|cross_session|cross_subject --visual wilor|dino`），使用 `TrialBlockBatches`、`EmbeddedMANO`、`build_model` 与 AdamW（CUDA BF16 / CPU FP32） |
| `scripts/evaluate.py` | 测试集评测入口（加载最终 epoch checkpoint，核对 `protocol` 匹配，输出 MPJPE/PVE、区域/表面接触 F1、力 MAE） |
| `myobridge/model.py` | `MyoBridge.forward()`：`project_visual` → `GranularityMatchedEncoder`（MoT + 无特征门控 TCN sEMG 编码器）→ `PoolRouting`（区域门控 sEMG 残差）→ `pose` + `forward_mano` → `RegionalVertexLifting` → `ContactSupportedForceField` |
| `baselines/README.md` / `python -m baselines.run` | 共享数据划分与指标的 11 个基线接口（OpenTouch、EgoTouch、EgoTactile、EgoPressure、MoT、HBridge、NeuroPose、EMGFormer、vemg2pose、HaMeR、WiLoR） |

## 源码核验细微差异（代码 vs 论文）

1. **`build_model()` 默认构造细节：** `myobridge/model.py` 的 `build_model()` 将 `encoder.emg_encoder` 替换为 `NoFeatureGate(channels=18, dim=dim, temporal_refinement=True)`，并将 `router` 替换为 `PoolRouting`（池化 8 状态 + 标量 sigmoid 门控注入 sEMG 残差），同时用独立 RNG 种子作用域（`seed` / `80000+seed` / `93000+seed`）保证复现性。
2. **外部依赖：** 仓库不包含 MANO 授权文件与 WiLoR 权重，checkpoint 也不保存 MANO buffers；公开冻结 `splits.json` 仅包含 **cross-trial**（`13,599 TRAIN / 6,800 val / 13,590 TEST`），cross-session 与 cross-subject 需自行提供经审核的元数据与冻结划分。
3. **数据集说明：** README 明确标注仅分发修正后的 `pressure2`（`>0.2` 估算牛顿阈值产生接触标签），并再次提醒力值为估算而非独立标定。

## 与其他归档关系

- [论文全文核对](../papers/egomyo_arxiv_2611_34224.md)
- [官方项目页核查](../sites/egomyo-github-io.md)
- [EgoMyo 唯一实体节点](../../wiki/entities/paper-egomyo.md)
