# Robustifying Neural Policies for Planetary Landing through Population-Based Adversarial Reinforcement Learning（arXiv:2612.22440v1）

- **标题：** Robustifying Neural Policies for Planetary Landing through Population-Based Adversarial Reinforcement Learning
- **作者：** Miguel Leiva-Vélez, Andrea Scorsoglio, Nicolas Gaston Rozado, Hodei Urrutxua, Víctor Rodríguez-Fernández, Roberto Furfaro
- **机构（PDF 第 1 页原文署名）：**
  - Universidad Politécnica de Madrid (UPM), Madrid, Spain（Miguel Leiva-Vélez, ETSI Aeronáutica y del Espacio, 通讯作者；Víctor Rodríguez-Fernández, Dept. of Computer Systems Engineering）
  - University of Arizona, Tucson, Arizona, USA（Andrea Scorsoglio, Space4 Center；Roberto Furfaro, Dept. of Systems and Industrial Engineering & Dept. of Aerospace and Mechanical Engineering）
  - Indra Sistemas S.A., Alcobendas, Madrid, Spain（Nicolas Gaston Rozado, Senior Researcher）
  - Universidad Rey Juan Carlos (URJC), Fuenlabrada, Spain（Hodei Urrutxua, Escuela de Ingeniería de Fuenlabrada）
- **版本与日期：** arXiv:2612.22440v1，[Submitted on 14 Dec 2026]（截至 2026-12-23 仅见 `v1`）
- **分类与篇幅：** `eess.SY`；36 pages, 9 figures, 6 tables
- **论文链接：** <https://arxiv.org/abs/2612.22440>（[v1 HTML 全文](https://arxiv.org/html/2612.22440v1) | [v1 PDF](https://arxiv.org/pdf/2612.22440v1)）
- **代码与数据仓库：** <https://github.com/RocketNeurons/adversarial-landing-league>（归档见 [`sources/repos/adversarial-landing-league.md`](../repos/adversarial-landing-league.md)）
- **项目页：** 无独立项目主页（代码、训练权重、训练记录与图表数据统一发布于上述 GitHub 仓库及 Releases `v1.1`）
- **开源状态：** **已开源**（MIT License；含 C/PufferLib 6-DoF 仿真器、双策略 PPO/对抗联赛训练代码、144 个论文策略权重、评估与渲染脚本及图表复现数据）
- **核对范围：** 已通读 arXiv:2612.22440v1 HTML 全文（§1 引言、§2 6-DoF 着陆建模与扰动包络 Table 1–2、§3 策略/网络/奖励/训练管线/评测协议/算力 Table 3–5、§4 全部实验与消融 Table 6、§5 讨论与结论、资助/致谢/代码数据声明与参考文献），并用 `pdftotext` 核对 PDF 第 1 页全部 6 位作者与 4 家机构署名（arXiv HTML 页面漏渲染了前 5 位作者的单位信息）。此外已核对同组 3-DOF 前作 [arXiv:2610.20252v2](https://arxiv.org/abs/2610.20252) 全文 HTML，明确区分两篇论文。
- **通读：** 已完成

> **机构与前作核对备注：**
> 1. 除线索提及的 UPM、Indra Sistemas 与 University of Arizona 外，PDF 第 1 页明确署名第 4 家机构 **Universidad Rey Juan Carlos (URJC)**（Hodei Urrutxua）。
> 2. 与同组 3-DOF 前作 *Adversarial Reinforcement Learning for Robust Planetary Landing*（[arXiv:2610.20252v2](https://arxiv.org/abs/2610.20252)，提交 2026-10-14、修订 2026-10-22；作者含 Leiva-Vélez、Gaston-Rozado、Scorsoglio、Urrutxua、Rodríguez-Fernández、Furfaro，聚焦单对手 3-DOF 月球着陆）不同，本文（`2612.22440v1`）扩展至 **6-DoF（带万向节主发动机 + 16 个 RCS 推力器）+ 精确力矩权威度检查 + 非对称对抗联赛（不断增长的对手种群）**。本文参考文献 [29] 亦引用该 3-DOF 工作的 SPAICE 2026 会议版（DOI 链接至 `10.5281/zenodo.24024876`，本次访问 Zenodo 返回 403 未单独核验该页面）。

## 核心摘录

1. **问题动机与 DR 缺口（§1, §4.2）：** 现有深度强化学习（DRL）动力着陆策略普遍依赖域随机化（DR）提升鲁棒性，但高维时序扰动空间中，独立或结构化随机采样难以撞上“协同攻击策略薄弱环节”的稀少扰动历史。在相同物理有界扰动包络下，经结构化随机扰动微调的策略 $\pi_S$ 在随机测试集上成功率高达 **99.99%**（$s_0$–$s_8$），却在首轮学习的单对手 $\alpha_0$ 攻击下平均成功率跌至 **39.7%**（$s_6$ 以上几乎全部失败）。
2. **6-DoF 着陆器与物理有界扰动包络（§2, Table 1–2）：** 采用 Apollo 登月舱量级参数（边长 4 m 刚体立方体、初始质量 `10,334 kg`、转动惯量 `27,557 kg·m²` 固定、主推力上限 `27,000 N`、`I_sp = 311 s`、月面重力 `1.625 m/s²`、万向节 `±6°` / `0.2°/s`、16 个 `440 N` RCS 开关推力器、4 条着陆腿，步长 `0.1 s` RK4 积分）。主推力假设过质心不产生力矩，姿态完全依赖 RCS。五类扰动通道共 25 维指令，由单一严重度 $s\in[0,1]$（评测 $s_0=0$ 至 $s_8=0.5$，$s_j=j/16$）缩放：外力（`F_max=2500 N`, `λ=0.95`）、外力矩（`τ_max=2500 N·m`, `λ=0.95`）、主发动机推力损失（`ℓ_max=20%`, `λ_T=0.98`，损失推力不省燃料）、推力偏斜（`δ_max=5°`, 限速 `1°/s`）、永久锁定 RCS 失效（每 2 s 检查，受**精确最小力矩权威度规则**约束：每轴向 ≥3 个推力器且最弱方向力矩 ≥ `1.5 × s × τ_max`；完整状态为 `3048 N·m`）。
3. **协同失效机制（§4.4）：** 在 $s_4$ 级别，$\pi_S$ 面对完整 $\alpha_0$ 仅 **6%** 成功率，但仅保留 $\alpha_0$ 的 RCS 失效时仍有 **98%**，仅保留外部载荷/发动机退化时为 **100%**；证明致命失效来自“先削弱最弱轴向力矩权威度，再沿该方向施加持续载荷与偏斜”的协同攻击。
4. **网络与两阶段观测增强（§3.2, Table 3）：** 着陆策略（68 维观测、19 维动作、158,739 参数）与对手（82 维观测、25 维动作、161,305 参数）均采用线性编码器 + 3 层 128 单元 **MinGRU** + 线性解码器，动作采用状态无关方差的高斯分布并由仿真器截断至 `[-1,1]`。新增**近场缩放观测组**（6 维）与**扰动观测器残差组**（6 维）；消融显示去掉这两组后 $\pi_0$ 成功率从 **99.8%** 降至 **95.1%**、平均落点偏差从 **1.3 m** 增至 **6.2 m**。全部观测为精确无噪声状态。
5. **非对称对抗联赛（§3.5, Table 4–5）：** 经 4 轮 PufferLib Protein 贝叶斯超参搜索预热（400/100/48/24 次实验）分别得到 $\pi_0$、$\pi_S$、$\alpha_0$ 与对抗微调超参。随后进行 10 轮联赛（每轮 = 攻击步 + 防御步 + 晋级门控）：每轮对当前冠军训练 **8 个对手**（各 `5×10⁸` 步，4 种策略 × 2 种子：`scratch` / `warm` 从最强对手热启动 / `midrange` 下半程严重度 / `history` 攻击历史全部冠军）；挑战者（冠军副本）在 **25% 标称 + 25% 结构化随机 + 50% 种群对手（PFSP 采样，活跃上限 40）** 上训练 `2.4×10⁸` 步，并须同时在最差和平均成功率上超过冠军 >2 个二项标准误且标称/随机/落点/触地速度/燃料不超容忍度方可晋级。
6. **主要定量结果（§4.3, Table 6, 留出 3 种子 × 2048 回合/级）：**
   - $\pi_0$（标称）：标称 99.8% / 偏差 1.33 m / 随机 35.0% / $\alpha_0$ 11.4% / 种群最难 11.1%
   - $\pi_S$（DR）：标称 100% / 偏差 2.23 m / 随机 99.99% / $\alpha_0$ 39.7% / 种群最难 70.9%
   - $\pi_L$（第 10 轮最终）：标称 **100%** / 偏差 **1.50 m** / 随机 **99.9%** / $\alpha_0$ **99.97%** / 种群最难 **91.9%**；新从头对手审计 `5×10⁸` 步 **96.7%**、`10⁹` 步 **82.2%**、`2×10⁹` 步 **74.0%**
   - 跨 4 次独立种子联赛在 $s_8$ 级别对全部种群平均成功率从 **$62\pm6\%$** 提升至 **$98.2\pm0.4\%$**；3 次重复联赛最终种群最难成功率 95.2%–98.2%，标称偏差 1.52–2.02 m，燃料不高于 $\pi_0$。
7. **漏洞演化与算力边界（§4.3–4.4）：** 早期漏洞具有跨策略通用性（第 2 轮跨联赛破防迁徙 12/18 配对），后期漏洞高度策略特异（最终策略仅 1/18）；第 6 轮起热启动对手破防率显著高于从头训练（16/40 vs 3/40）；纯随机同等时长训练对照仍被 4/4 个低预算新对手击破。晚期剩余弱点转为攻击最窄裕度（触地速度 >1.5 m/s，203/256 失败回合中位数 1.7 m/s），在额外 10× 防御预算的一轮训练后被补齐，研究预算内未观察到鲁棒性上限。
8. **资助与 AI 声明：** 获西班牙 AEI PID2024-161963OB-C22（ACTIVATION）、Comunidad de Madrid–UPM 2023–2026 Line A 及 PID2024-161963OB-C21 资助；作者声明使用生成式 AI 辅助代码开发/审查及文稿润色，全部结果经作者验证并承担全部责任。

## 对 wiki 的映射

- 独立论文实体页：[`wiki/entities/paper-adversarial-landing-league.md`](../../wiki/entities/paper-adversarial-landing-league.md)
- 关联概念/方法/实体页：[`wiki/concepts/powered-descent-guidance.md`](../../wiki/concepts/powered-descent-guidance.md)、[`wiki/concepts/domain-randomization.md`](../../wiki/concepts/domain-randomization.md)、[`wiki/methods/ppo.md`](../../wiki/methods/ppo.md)、[`wiki/entities/paper-rarl-robust-adversarial-rl.md`](../../wiki/entities/paper-rarl-robust-adversarial-rl.md)、[`wiki/entities/paper-alphastar.md`](../../wiki/entities/paper-alphastar.md)
- 纵深路线挂载：[`roadmap/depth-rocket-landing.md`](../../roadmap/depth-rocket-landing.md) Stage 6
