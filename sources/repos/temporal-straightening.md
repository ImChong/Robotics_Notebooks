# agentic-learning-ai-lab/temporal-straightening

> 来源归档（repo · 官方代码仓库）

- **仓库：** https://github.com/agentic-learning-ai-lab/temporal-straightening
- **描述：** Official code for *Temporal Straightening for Latent Planning*（ICML 2026 Camera Ready）
- **许可证：** MIT
- **最近推送：** 2026-09-10（核查日：2026-12-29，134 stars）
- **对应论文：** [Temporal Straightening for Latent Planning（arXiv:2603.12231）](../papers/temporal_straightening_arxiv_2603_12231.md)
- **项目页：** [agenticlearning.ai/temporal-straightening](../sites/temporal-straightening.md)
- **核对范围：** GitHub API 元数据、根目录结构、`README.md`、`UPDATES.md`、`train.py`（模型初始化与训练循环）及 `plan.py`（`load_model`、`PlanWorkspace`、`perform_planning`）。未本地安装运行 MuJoCo 2.10。
- **通读：** 已完成

## 目录与运行入口

| 路径 | 职责 |
|---|---|
| `train.py` | Hydra 驱动训练入口（`Trainer`：实例化 encoder / projector / action_encoder / proprio_encoder / predictor / decoder，启用 `training.straighten` 与 `stop_grad`/`vcreg`，Accelerator 分布式训练） |
| `plan.py` | Hydra + submitit 规划入口（`load_model` 加载权重，`PlanWorkspace` 构造规划器与 `PlanEvaluator`，支持 `plan_gd.yaml`、`plan_cem.yaml`、`plan_gd_mpc.yaml`） |
| `models/`、`planning/`、`datasets/`、`env/` | 世界模型定义、GD/CEM/MPC 规划器、DINO-WM 格式轨迹切片数据集、Wall/PointMaze/PushT 环境（基于 DINO-WM 改造） |
| `conf/` | Hydra 配置：`train.yaml`、`env/`、`encoder/`（`dino` / `dino_channel` / `dino_global` / `scratch_resnet` / `scratch_resnet_spatial` / `scratch_resnet_gem`）、`plan_*.yaml` |
| `UPDATES.md` | 2026-09-10 重要修复记录与全量重跑 Table 1 |

## 常用 CLI（摘自官方 README）

```bash
# 训练（示例：DINOv2 patch + channel projector + aggcos 曲率正则）
python train.py --config-name train.yaml env=point_maze \
  encoder=dino_channel training.straighten=aggcos1e-1

# 规划（开环 GD / 开环 CEM / 闭环 GD-MPC）
python plan.py --config-name plan_gd.yaml ckpt_base_path=<ckpt_root> model_name=<model_name>
python plan.py --config-name plan_cem.yaml ckpt_base_path=<ckpt_root> model_name=<model_name>
python plan.py --config-name plan_gd_mpc.yaml ckpt_base_path=<ckpt_root> model_name=<model_name>
```

## 重要工程修复（`UPDATES.md`，2026-09-10）

1. **`dino_global` 预测器尺寸（commit `64a7585`）：** 原代码在 `forward()` 中才设置 `latent_ndim`，导致构造预测器时误按 $14\times14$ 尺寸生成因果掩码，使历史 token 退化为复制任务。修复后该行全部指标大幅提升，结论不变。
2. **PushT 随机目标角度包裹：** 仅影响随机采样目标；论文数据集目标协议不受影响。
3. **`TrajSlicerDataset` train/val 划分完整性：** 快速加载路径绕过了子集索引映射造成泄露；修复并全量重跑所有行后结论仍稳健（但原论文 ResNet $14\times14\times8$ 无拉直基线在 Wall/Medium 偏低部分源自训练不稳定）。
4. **补充 `scratch_resnet_gem` 编码器（来自 AdaJEPA）：** 对应论文 PushT 上 `ResNet (scratch), 1×384` 一行实际使用的 GeM 池化版本。
5. **补回 `env/wall/data`：** 此前被 `.gitignore` 忽略导致 wall 规划导入失败。

## 沉淀到 wiki

- [Temporal Straightening](../../wiki/entities/paper-temporal-straightening.md)
