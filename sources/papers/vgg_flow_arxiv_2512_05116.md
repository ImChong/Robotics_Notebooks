# Value Gradient Guidance for Flow Matching Alignment（arXiv:2512.05116）

> 来源归档

- **标题：** Value Gradient Guidance for Flow Matching Alignment（VGG-Flow）
- **作者：** Zhen Liu, Tim Z. Xiao, Carles Domingo-Enrich, Weiyang Liu, Dinghuai Zhang（注：`lzzcd001/vggflow` README BibTeX 中 Weiyang Liu 与 Carles Domingo-Enrich 顺序互换，以 arXiv v2 原文为准）
- **机构：** 香港中文大学（CUHK）、香港中文大学（深圳）（CUHK-Shenzhen）、图宾根大学（University of Tübingen）、微软研究院（Microsoft Research）、蒙特利尔学习算法研究所（Mila – Quebec AI Institute）
- **会议 / 年份：** NeurIPS 2025（26 页，20 图）
- **arXiv：** <https://arxiv.org/abs/2512.05116> · HTML v2：<https://arxiv.org/html/2512.05116v2>
- **项目页：** <https://vggflow25.github.io/>
- **代码：** <https://github.com/lzzcd001/vggflow>
- **版本：** arXiv:2512.05116v2（2026-03-03；v1 提交于 2025-12-04）
- **类型：** paper
- **入库日期：** 2026-12-28
- **核对范围：** 通读 `arXiv:2512.05116v2` HTML 全文（§1–§7、Table 1、Appendix A–C、Limitations/Checklist）及官方仓库 `lzzcd001/vggflow` 的 `README.md`、`train_vggflow.py`、`lib/vggflow/algorithm.py`；未重跑 SD3 GPU 训练。
- **通读：** 已完成

## 核心摘录

1. **最优控制松弛目标（§4.1，式 6–8）：** 将预训练流匹配模型对齐写成确定性最优控制问题，以残差速度 `ṽ_θ = v_θ - v_base` 的二次能量 `λ/2 ∫ ‖ṽ‖² dt` 加负终端奖励 `-r(x_1)` 为代价，由 HJB 方程导出最优速度修正 `ṽ* = -(1/λ)∇V(x,t)`。
2. **价值梯度匹配与一致性损失（§4.2，式 9–16）：** 不直接学标量价值 `V`，而对 HJB 求空间梯度得到 `g_φ ≈ ∇V` 需满足的一致性 PDE 与边界条件 `g_φ(x,1) = -∇r(x)`；结合单步 Euler 预测 `x̂_1 = x_t + (1-t) sg(v(x_t,t))` 的奖励梯度与可学习残差 `ν_φ` 参数化 `g_φ`。
3. **有限差分近似（Appendix C.1，式 43–45）：** 为避免二阶导反传开销，使用有限差分与 `stop-gradient` 近似时间导数与空间方向导数；在 `lib/vggflow/algorithm.py` 中对应 `eps_step=1e-4`、`eps_time=1e-4`。
4. **实验结果（Table 1，SD3 20 步 Euler、400 更新步、3 seeds、LoRA rank=8）：** Aesthetic Score 上 Reward 8.24（ReFL 10.00 / DRaFT 9.54 / AM 6.87）、DreamSim Diversity 22.12（Base 23.12 / ReFL 5.59 / AM 22.34）、FID 375（Base 212 / ReFL 1338 / AM 465）；HPSv2 Reward 3.86（×10⁻¹）、PickScore Reward 23.21。论文强调在 reward–diversity–FID Pareto 前沿上优于早停基线。
5. **与 AM 的关系及局限（§6、Appendix C.1）：** 相比基于 SDE 与伴随 ODE 的 Adjoint Matching，VGG-Flow 直接在 ODE 上做摊销式局部梯度匹配并支持转移子采样（5 个 bin 取 1）；但二次速度惩罚是 KL 散度的松弛近似（仅在较小 λ 下近似良好），有限差分加禁用二阶导会引入偏差，且未在机器人动作控制任务上实验。
6. **原文勘误与实现细节：** `v2` §3.1 式 (1) 误将条件速度写成 `u(x_t|x_1) = (1-t)x_t + tx_1`（应为插值状态 `x_t`）；§4.2 式 (16) 默认 `η_t = t²`。

## 对 wiki 的映射

- [VGG-Flow 实体页](../../wiki/entities/paper-vgg-flow.md)
- [最优控制视角下的流策略优化全景](../../wiki/queries/flow-policy-optimal-control-map.md)
- [VGG-Flow 项目页归档](../sites/vggflow.md)
- [VGG-Flow 仓库归档](../repos/vggflow.md)
- [触发公众号解读](../blogs/wechat_tju_rl_lab_flow_policy_optimal_control_2026-12-14.md)
