# 论文分享 | 最优控制视角下的流策略优化

> 来源归档：微信公众号技术解读（二手资料，非原始论文）

- **标题：** 论文分享 | 最优控制视角下的流策略优化
- **公众号 / 作者：** TJU强化学习实验室 / 强化学习实验室（文字：廖睿浩，编辑：刘若彤）
- **发布时间：** 2026-12-14 16:51
- **类型：** blog
- **原始链接：** <https://mp.weixin.qq.com/s/1vDqB2Mc9Evma4KL8xEJzA>
- **入库日期：** 2026-12-28
- **核对范围：** 经 Orca 内置浏览器读取标题、公众号、作者、发布时间、完整正文（10,343 字符）及全部参考文献与代码链接；同步直接核对并通读所引三篇新论文全文 HTML（`2512.05116v2`、`2409.08861v5`、`2601.14234v4`）、复用库内已有 `2210.02747v2` 全文归档，核查 `vggflow25.github.io`、`colinqiyangli.github.io/qam`、`lzzcd001/vggflow`、`microsoft/soc-fine-tuning-sd`、`ColinQiyangLi/qam`、`RLinf/RLinf#1811` 与 `ruio248/RLinf@9a968d703dab446fd09c0e4c21ddea9e3fd770eb`。未重跑训练实验，未核对知乎专栏二手解读（[5][6]）。
- **通读：** 已完成
- **版权说明：** 本文为公众号原创技术解读，本归档仅提炼结构化主线与一手核对结论，不转存原文全文与图片。

## 文章主线（提炼）

1. **多步生成的信用分配问题：** 流策略执行 1 个环境动作需迭代 K 步；critic 仅在终点给出动作价值梯度。直接用 BPTT 沿生成轨迹反传时，中间步速度梯度受后续各步 Jacobian 连乘影响（文中以标量 1D、步长 h=0.1、连乘因子 c=0.5 与 c=2 举例，说明经过 4 步后幅度可差为末步的 1/16 与 16 倍），易衰减或放大。
2. **确定性最优控制与 HJB：** 固定观测 s，以行为速度场 b 为基准、速度修正 u_t 为控制量，最小化二次控制能量与负终点收益之差；由 Bellman 最优性原理导出 HJB 方程及局部最优条件 u*(t,x) = -∇V_det(t,x)/λ。
3. **VGG-Flow：** 在确定性动力学下，用网络直接参数化价值梯度场 g_φ ≈ ∇V，通过 HJB 一致性残差（实现上以有限差分 + stop-gradient 避免二阶导开销）与终端边界条件训练，并以单步 Euler 外推奖励梯度加残差做启发式初始化。
4. **随机最优控制与 Adjoint Matching（AM）：** 确定性 ODE 的路径 KL 对小扰动即无穷大；改用与原 ODE 同边缘的参考 SDE 与 memoryless 噪声调度（使 X_0 ⊥ X_1，起点维持高斯分布），经 Girsanov 定理将路径 KL 转为逐步控制能量。结合 PMP 与随机 HJB，删去最优处条件均值为零的反馈 Jacobian 项，沿参考漂移回传得到精简伴随（lean adjoint），化为逐步回归目标。
5. **QAM 与代码实践：** 在 RL 中令终点奖励 R(a) = Q(s,a)，线性插值 X_t = (1-t)Z + tA 导出参考漂移 2b - X_t/t。文末结合作者本人提交的 `RLinf/RLinf#1811`（`rlinf/algorithms/qam.py`），逐行对照正向 SDE 采样（分母 `t+h`、末步确定性 Euler）、终端 `end.clamp(-1, 1)` 伴随初始化、反向 `vjp` 递推与 `qam_loss` 逐步匹配损失（以及更新前 EMA）。
6. **总结与展望：** 对比 BPTT、VGG-Flow（需额外训练价值梯度网络）与 AM（需沿采样轨迹串行计算参考漂移 VJP），指出终端奖励梯度估计误差传播与高维多模态具身策略的效率权衡仍是开放问题。

## 一手来源核对与差异记录（2026-12-28 实测）

| 项目 | 公众号表述 | 一手来源核对结论 | 核对依据 |
|---|---|---|---|
| **VGG-Flow 版本** | 链接指向 `arXiv:2512.05116v1` | arXiv 最新为 **`v2`**（2026-03-03，NeurIPS 2025）；`v2` 正文 §3.1 式 (1) 自身存在小笔误（把条件速度写成 `(1-t)x_t+tx_1`） | `export.arxiv.org` API、`2512.05116v2` HTML |
| **AM 论文版本与代码** | 引 `arXiv:2409.08861`（ICLR 2025），未单列官方仓库 | 最新为 **`v5`**（2025-01-07，FAIR/Meta）；官方开源实现为 [`microsoft/soc-fine-tuning-sd`](https://github.com/microsoft/soc-fine-tuning-sd)（MIT） | `2409.08861v5` HTML、GitHub API |
| **QAM 论文版本与会议** | 引 `arXiv:2601.14234v4`（ICLR 2026） | 一致：arXiv 最新 **`v4`**（2026-05-18，UC Berkeley），致谢含 ICLR 审稿人；公式 (4)(17) 有 `x_1+x_0` 笔误（源码 `agents/qam.py` 为 `x_1 - x_0`） | `2601.14234v4` HTML、OpenReview、`ColinQiyangLi/qam` |
| **RLinf PR #1811 状态** | 表述为“在我给 RLinf 接入 QAM 的实现里”，链至 `ruio248/RLinf@9a968d70` | **截至 2026-12-28，`RLinf/RLinf#1811` 仍为 `open`（未合入上游 `main`）**；不应将 `rlinf/algorithms/qam.py` 视为已合并主干能力 | GitHub API `repos/RLinf/RLinf/pulls/1811` |
| **`rlinf/algorithms/qam.py` 逐行映射** | 逐行解释 `t+h`、`2*v - x/(t+h)`、末步 slow ODE、`end.clamp(-1,1)`、反向 `+ h * vjp`、`(fine-base)*2/sigma + sigma*adjs` | **核对一致**；补充差异：官方 JAX 版 `ColinQiyangLi/qam/agents/qam.py` 支持可选 `residual`、`clip_adj`、`use_target_grad` 及 `QAM-FQL`/`QAM-EDIT` 扩展，且 `qam_update` 将 EMA 放在 `optimizer.step()` 前以对齐 JAX `apply_loss_fn` 读取旧 `params` 的行为 | `ruio248/RLinf@9a968d70`、`ColinQiyangLi/qam` |
| **Flow Matching 论文** | 引 `arXiv:2210.02747`（ICLR 2023） | 复用库内已有全文归档，不重复建页 | [Flow Matching 归档](../papers/lipman_flow_matching_arxiv_2210_02747.md) |
| **知乎专栏 [5][6]** | 引用黄 ABC 两篇知乎专栏 | 属二手博客解读，本次未核查正文，不作为一手事实依据 | 原文参考文献区 |

## 所引一手资料与开放状态核查（2026-12-28）

| 资料 | 一手链接 / 版本 | 核查状态 |
|---|---|---|
| Flow Matching | [arXiv:2210.02747v2](https://arxiv.org/abs/2210.02747)（ICLR 2023） | 库内已归档，直接复用 |
| VGG-Flow | [arXiv:2512.05116v2](https://arxiv.org/abs/2512.05116)（NeurIPS 2025）· [项目页](https://vggflow25.github.io/) · [`lzzcd001/vggflow`](https://github.com/lzzcd001/vggflow) | **已开源**（无 LICENSE） |
| Adjoint Matching | [arXiv:2409.08861v5](https://arxiv.org/abs/2409.08861)（ICLR 2025）· [`microsoft/soc-fine-tuning-sd`](https://github.com/microsoft/soc-fine-tuning-sd) | **已开源**（MIT，SD 1.5 实现） |
| QAM | [arXiv:2601.14234v4](https://arxiv.org/abs/2601.14234)（ICLR 2026）· [项目页](https://colinqiyangli.github.io/qam) · [`ColinQiyangLi/qam`](https://github.com/ColinQiyangLi/qam) | **已开源**（MIT，含实验数据 `exp_data/`） |
| RLinf PR #1811 | [`RLinf/RLinf#1811`](https://github.com/RLinf/RLinf/pull/1811)（fork: `ruio248/RLinf@9a968d70`） | **待合并（open）** |

## 对 wiki / sources 的映射

- [VGG-Flow 论文归档](../papers/vgg_flow_arxiv_2512_05116.md) / [VGG-Flow 实体页](../../wiki/entities/paper-vgg-flow.md)
- [Adjoint Matching 论文归档](../papers/adjoint_matching_arxiv_2409_08861.md) / [Adjoint Matching 实体页](../../wiki/entities/paper-adjoint-matching.md)
- [QAM 论文归档](../papers/qam_arxiv_2601_14234.md) / [QAM 实体页](../../wiki/entities/paper-qam.md)
- [最优控制视角下的流策略优化全景（Query）](../../wiki/queries/flow-policy-optimal-control-map.md)
- [Flow Matching 论文归档](../papers/lipman_flow_matching_arxiv_2210_02747.md) / [Flow Matching 实体页](../../wiki/entities/paper-flow-matching-generative-modeling.md)
