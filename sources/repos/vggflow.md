# lzzcd001/vggflow（VGG-Flow 官方代码）

> 来源归档

- **标题：** VGG-Flow Official Implementation
- **代码：** <https://github.com/lzzcd001/vggflow>
- **论文：** [arXiv:2512.05116](../papers/vgg_flow_arxiv_2512_05116.md)（NeurIPS 2025）
- **项目页：** [vggflow25.github.io](../sites/vggflow.md)
- **类型：** repo
- **默认分支：** `main`（最近推送 `2026-03-11`）
- **许可证：** **未声明**（GitHub API `license: None`）
- **核查日期：** 2026-12-28
- **一句话说明：** 基于 PyTorch + Diffusers（`stabilityai/stable-diffusion-3-medium-diffusers`）+ PEFT LoRA 的 VGG-Flow 官方实现，支持 `aesthetic_score`、`pickscore`、`imagereward`、`hpscore` 四类奖励微调。

## 关键入口与模块

| 路径 | 职责 |
|---|---|
| `train_vggflow.py` | 分布式训练入口（`torchrun`），组装 SD3 pipeline、LoRA、value_net（`lora` / `copy` / `small`）、`TrajectorySampler`、`VGGFlowAlgorithm`、`VGGFlowTrainer` |
| `lib/vggflow/algorithm.py` | `compute_velocity_target`（单步 Euler 外推 + 参考分支 `disable_adapters()` + value_net 修正）与 `compute_value_consistency_loss`（`eps_step=1e-4`, `eps_time=1e-4` 有限差分 + 终端边界损失） |
| `lib/vggflow/value_network.py` / `reward_gradient.py` / `trainer.py` | 价值梯度网络封装、奖励梯度计算与内层训练循环 |
| `lib/training/sampler.py` | 轨迹采样（`sample_epoch`） |
| `config/{default_config,aesthetic,pickscore,imagereward,hpsv2}.py` | 默认配置与奖励预设 |

## 启动示例（README）

```bash
torchrun --standalone --nproc_per_node=2 train_vggflow.py \
  --config=config/aesthetic.py --seed=1 --exp_name=exp_aesthetic
```

## 边界说明

- 仓库仅提供文生图 SD3 LoRA 实现，不含机器人控制/操作环境。
- 未声明开源许可证，商用或再分发前需确认作者授权。

## 关联归档

- [VGG-Flow 实体页](../../wiki/entities/paper-vgg-flow.md)
- [VGG-Flow 论文归档](../papers/vgg_flow_arxiv_2512_05116.md)
