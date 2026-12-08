# Learning to Fold: prizewinning solution at LeHome Challenge 2026（arXiv:2606.27163v3 全文通读）

> 来源归档（paper 原文精读 · arXiv HTML v3）

- **标题：** Learning to Fold: prizewinning solution at LeHome Challenge 2026 (1st place online, 2nd offline)
- **作者：** Ilia Larchenko（独立研究者）
- **原始链接：** <https://arxiv.org/html/2606.27163>（`arXiv:2606.27163v3 [cs.RO]`，2026-09-20 更新；PDF：<https://arxiv.org/pdf/2606.27163>）
- **入库日期：** 2026-12-08
- **核对范围：** 通读 `arXiv:2606.27163v3` 完整 HTML 全文（§1–§10 及 References），逐节核对 RL 训练（AWR 采样重加权 + RECAP 优势条件 + 3 次/1 次 checkpoint 回滚）、辅助头（§5）、CUPED 阻尼价值基线与陈旧 rollout 分段回退（§6.2–6.5）、Thompson sampling 在线推理调参（§7）、线上 62 队榜单（§8）及 1 周冲刺 Sim2Real（三桶混合、单位 bug 修复、线下 865/1080 第 2 名，§9）与 §10 反思。
- **通读：** 已完成

## 全文通读核对要点（v3 校准）

1. **架构与训练设置（§2.6、§4）：** 基于作者 2025 BEHAVIOR-1K 冠军对 $\pi_{0.5}$ 的改进版（冻结 SigLIP-So400m/14 + Gemma-2B prefix + Gemma-300M 30-step 12-DoF flow-matching action expert，丢弃文本输入，保留训练期 FAST 辅助词元、相关流匹配噪声 $\beta=0.5$、跨层 KV-cache 混合与多样本流匹配）；新增 Exclusive Self-Attention（XSA）、garment-type token、advantage token + multi-signal AdaRMS 与逐时间步平滑动作归一化 $\sigma_d(t)=a_d+s_d\sqrt{t+e_d}$；单台 H200（batch 192，约 300k steps + 20k BC warmup）训练，RTX PRO 6000 采集约 12,500 回合（约 4.3M 帧）。
2. **AWR 采样 + RECAP 条件与偏差校正（§2.3、§6.2–6.6）：** 不在 loss 加权而是通过采样概率 $P\propto e^{\mathrm{clip}(A,-2,2)}$ 执行 AWR，保证 batch 利用率并用逆概率权 $w_i = 1/(N p_i T_{\mathrm{ep}})$ 去偏辅助头；v3 更正了 v1/v2 对 CUPED $\alpha^*$ 的误判——原报告误以为无法在 rollout 上直接估算，事后复测历史上各阶段约 **0.4–0.8**（实操固定 $\alpha_s=0.5$ 接近中位）；对最后 $K=30$ 帧做 tail 线性插值并对最后 20 帧加 $20\times$ BCE 权重以缓解「临近成功却多来自失败长尾」的低估偏差；陈旧 rollout 权重每轮 $\times 0.98$ 衰减并平滑混合至基于客观段落结果的分段基线 $A^{\mathrm{seg}}$；前 20% 紧致成功回合获 $\Delta A=0.3$ 精度加成。
3. **推理期调优（§7、Table 4）：** Thompson sampling bandit 仅在无偏 `random/full` rollout 更新并逐轮衰减；最终冻结为短重规划窗口（长/短袖 $n_e=5$，长/短裤 $n_e=3$，对应约 0.1–0.17 s @ 30 Hz）、高 CFG（7–9）、$N=2\text{–}3$（Best-of-N 尽管与单步 $\Delta_{\mathrm{success}}$ 整体相关性接近 0，但仍能在多模态瓶颈处避开最差轨迹）。
4. **线上与线下 Sim2Real 边界（§8–§10）：** 线上仿真 62 队第 1（**79.63%**，领先第 2 名 6.1 pp；短裤 93.5% / 长裤 80.5% / 长袖 74.5% / 短袖 70.0%）；真机冲刺仅 1 周余且无法接触官方评测机（sim → 自家机 → 官方机），须剥离特权头与 CFG/Best-of-N，按 60% 官方 BC（500 ep）+ 30% 自家 teleop/DAgger（321+471=792 ep）+ 10% 强增强仿真回放（1,723 ep）微调，按速度因子（$\times 1.5 / \times 2.0 / \times 0.65$）对齐动作强度并修正 LeRobot 0.4.x 归一化 vs 角度制 10% 关节偏置 bug，最终维也纳决赛 **865/1080（第 2 名，sZs 895）**。作者自述多数工程改动作风属竞赛快速迭代，未做逐项受控消融，且流匹配模型在无人类 DAgger 干预下缺乏自主探索与脱困恢复能力。

## 对 wiki 的映射

- [`wiki/entities/paper-lehome-learning-to-fold.md`](../../wiki/entities/paper-lehome-learning-to-fold.md) — Learning to Fold 实体页（补齐全文通读依据与 v3 精确核对）
