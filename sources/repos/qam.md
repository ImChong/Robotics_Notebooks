# ColinQiyangLi/qam（QAM 官方代码）

> 来源归档

- **标题：** Q-learning with Adjoint Matching Official Repository
- **代码：** <https://github.com/ColinQiyangLi/qam>
- **论文：** [arXiv:2601.14234](../papers/qam_arxiv_2601_14234.md)（ICLR 2026）
- **项目页：** [colinqiyangli.github.io/qam](../sites/qam.md)
- **类型：** repo
- **默认分支：** `main`（最近推送 `2026-05-11`）
- **许可证：** MIT（138 stars）
- **核查日期：** 2026-12-28
- **一句话说明：** 基于 JAX/Flax（源自 `colinqiyangli/qc`）的 QAM 官方复现仓，覆盖 OGBench 50 任务（离线与离线到在线）、`QAM` / `QAM-FQL` / `QAM-EDIT` 变体、13+ 对比基线与 12 seeds 实验数据。

## 关键入口与模块

| 路径 | 职责 |
|---|---|
| `main.py` | 离线训练（`offline_steps=1M`）→ 离线到在线转换（`ReplayBuffer`）→ 在线微调（`online_steps=500k`）与周期评测入口 |
| `agents/qam.py` | `QAMAgent`：`critic_loss`（悲观集成 TD）、`adj_matching`（memoryless SDE + 末步 slow ODE + 反向 VJP 精简伴随）、`actor_loss`（BC flow + AM + 可选 FQL/EDIT）、`sample_actions`（ODE + 可选 EDIT/one-step + best-of-n）、`target_update`（更新前 EMA） |
| `agents/{bam,cgql,dcgql,dsrl,fawac,fbrac,fedit,fql,ifql,rebrac,rlpd}.py` | 对比基线实现（含 `2026-05-09` 修复的 QSM 实现） |
| `envs/{ogbench_utils,d4rl_utils,env_utils}.py` | OGBench / D4RL 环境与数据集加载（`puzzle-4x4` 与 `cube-quadruple` 100M 数据说明见 README） |
| `exp_data/` | 3 份 `.pkl` 实验结果数组（12 seeds × 每 50k 步）与 `sanity-check.ipynb` |

## 启动示例（README）

```bash
MUJOCO_GL=egl python main.py --run_group=reproduce --agent=agents/qam.py --tags=QAM --seed=10001 \
  --env_name=cube-triple-play-singletask-task2-v0 --sparse=False --horizon_length=5 \
  --agent.action_chunking=True --agent.inv_temp=3.0 --agent.fql_alpha=0.0 --agent.edit_scale=0.0
```

## 生态移植备注（未合并）

- 微信文章作者（`ruio248`）提交了面向 PyTorch / RLinf 的移植 PR [`RLinf/RLinf#1811`](https://github.com/RLinf/RLinf/pull/1811)（引用 fork 提交 `ruio248/RLinf@9a968d703dab446fd09c0e4c21ddea9e3fd770eb`，核心文件 `rlinf/algorithms/qam.py`）。截至 **2026-12-28**，该 PR 状态为 **`open`（尚未合并入 `RLinf/RLinf` 主干）**。其核心公式与官方 JAX 版一致，但将 EMA 显式置于 `optimizer.step()` 前以复现 JAX `apply_loss_fn` 读取旧 `params` 的语义，且未包含 `QAM-FQL`/`QAM-EDIT`/`residual` 分支。

## 关联归档

- [QAM 实体页](../../wiki/entities/paper-qam.md)
- [QAM 论文归档](../papers/qam_arxiv_2601_14234.md)
- [RLinf 仓库归档](rlinf.md)
