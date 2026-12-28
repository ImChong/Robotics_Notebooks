---
type: entity
project_id: discovery-of-action-abstraction
arxiv: "2612.28315"
project: https://xiaolanliu.github.io/Discovery-of-Action-Abstraction/
code: https://github.com/xiaolanliu/Discovery-of-Action-Abstraction
tags: [paper, manipulation, bimanual, imitation-learning, vla, xjtu, ace-robotics]
status: complete
updated: 2026-12-28
summary: "以 ELBO 耦合条件动作重构与进度对齐 B 样条运动模板，从无分段示范中无监督发现可复用技能并用 GRU 因果路由驱动多专家执行，在 RoboTwin 达 90.7% 成功率。"
original: ../../sources/papers/discovery-of-action-abstraction-arxiv-2612-28315.md
sources:
  - ../../sources/papers/discovery-of-action-abstraction-arxiv-2612-28315.md
  - ../../sources/sites/discovery-of-action-abstraction.md
  - ../../sources/repos/discovery-of-action-abstraction.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/imitation-learning.md
  - ../tasks/bimanual-manipulation.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/vla.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# Discovery of Action Abstraction：运动学正则化的无监督动作抽象发现

[arXiv:2612.28315v1](https://arxiv.org/abs/2612.28315v1) · [项目页](https://xiaolanliu.github.io/Discovery-of-Action-Abstraction/) · [静态网站仓](https://github.com/xiaolanliu/Discovery-of-Action-Abstraction)

## 一句话定义

通过耦合「策略可重构性」（条件动作似然）与「进度对齐共享运动模板」（B 样条几何正则），从无分段示范中无监督切分变长可复用技能，并经因果记忆路由与 EM 后验细化协调轻量 MLP 专家的框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ELBO | Evidence Lower Bound | 统一非因果离线后验与因果在线路由的变分目标 |
| MoE | Mixture of Experts | 每种发现技能对应一个 65M 参数 MLP 动作专家 |
| GRU | Gated Recurrent Unit | 维护跨技能切换历史以消除状态混叠的因果路由器 |
| EM | Expectation-Maximization | 随专家特化迭代重估技能边界与归属的细化过程 |
| TCP | Tool Center Point | 交叉专家预测误差分析采用的末端工具中心点 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | Unsupervised Discovery of Kinematics-Regularized Action Abstractions for Robotic Manipulation |
| 机构 | 西安交通大学（XJTU）、大晓机器人（Ace Robotics） |
| 版本 | arXiv:2612.28315v1（2026-12-17） |
| 骨干 / 专家 | Qwen3-VL-4B 共享视觉–语言骨干 + 发现到的 $K$ 个 65M MLP 专家（RoboTwin $K=4$，RoboDojo $K=5$） |
| 开源状态 | 仅公开静态项目网站（仓内 README 明确说明不含训练/推理实现、权重或 PDF） |

## 为什么重要

人工定义的语义技能（抓、放、擦）往往与底层控制模式错位：抓刚体与抓布料同名却需完全不同的接触轨迹，擦桌子与推扁物异名却共享相似运动学。固定长度切分又会截断连续原语，造成多模态梯度干扰。

## 核心原理

1. **进度对齐运动模板（$\mathcal{R}_{\mathrm{kin}}$）**：在双臂初始中点参考系中计算刚体增量 $\xi_i^h = \mathrm{Log}(\bar{T}_{i+1}^h (\bar{T}_i^h)^{-1})^\vee$，拼成双臂和/差 12 维向量 $y_i$，按累计几何行程 $u_i \in [0,1]$ 对齐不同快慢的片段，用 8 个 B 样条基函数模板 $\Phi_k(u)=B(u)W_k$ 拟合单位方向 $\nu_i$。
2. **联合变分发现**：用前向–后向推断与 Viterbi 解码联合求技能归属与变长边界，优化负 ELBO：动作 L1（拉普拉斯似然）重构代价 + $\mathrm{KL}(q_\omega \| \rho_0)$ + $\lambda \mathcal{R}_{\mathrm{kin}}$（默认 $\lambda=0.1$）。
3. **因果记忆路由与自适应执行步数**：状态查询注意力 `CausalAttn(s_t, o_t)` 接共享 GRU 更新历史状态 $h_t$，输出专家概率 $p_t$。执行步长随置信度动态调整：$E_t = \mathrm{clip}_{[E_{\min},H]}(\lceil \eta / (-\log p_t)\rceil)$——把握越低越早重观察。
4. **EM 后验细化**：专家变强后用因果先验 $\times$ 专家似然更新离线后验（E 步），再重训专家与路由器（M 步）。

## 流程总览

```mermaid
flowchart TD
  DEMO["无分段双臂示范"] --> KIN["刚体对数映射与行程进度归一化"]
  KIN --> DISC["前向-后向推断：动作重构 + B样条模板"]
  DISC --> VIT["Viterbi 解码变长技能分段 (K=4/5)"]
  VIT --> EXP["Qwen3-VL-4B + 65M MLP 专家群"]
  VIT --> RTR["状态查询注意力 + 共享 GRU 因果路由器"]
  EXP --> EM["EM 后验细化迭代"]
  RTR --> EM
  EM --> RUN["置信度自适应步长 E_t 闭环执行"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 官方仓库 `xiaolanliu/Discovery-of-Action-Abstraction` 仅含静态项目网页，README 明确说明不包含训练/推理代码）。

## 实验与评测

- **RoboTwin（50 双臂任务，Clean/Random 各 100 次）**：发现 4 技能，均值 **90.7%**（91.04% / 90.38%），高于 StarVLA-OFT 88.3%、Motus 87.9%、Qwen-OFT 86.4%、$\pi_{0.5}$ 79.8%。
- **RoboDojo（42 任务，3 种子）**：发现 5 技能，均分 **12.68** / 成功率 **9.09%**（Long-Horizon 24.30 / 16.17%，Memory 7.01 / 5.78%，Open 仍仅 1.58%）。
- **AgileX CobotMagic 真机（各 50 次，300 条示范）**：Pick Cubes 40/50（$\pi_{0.5}$ 42/50）、Fold T-Shirts **44/50**（0.91）、Fold Pants **41/50**（0.87）、Arrange Towels **34/50**（0.82 vs $\pi_{0.5}$ 16/50、0.44）。
- **消融**：RoboDojo 上无模板（$\lambda=0$）11.61 / 8.22%，无重构 11.52 / 8.23%，$\lambda=0.1$ 最优 12.68 / 9.09%；将 GRU 换成无记忆 MLP 令 Long-Horizon 由 22.07/14.25% 跌至 19.68/13.28%；再加 EM 细化升至 24.30/16.17%；$K_{\max}$ 从 4 增至 12，活跃技能数仅 4→5。

## 与其他工作对比

- 相比 **KinRT**（离线固定窗口运动学聚类）：后者不考量分段对条件策略是否可学且易截断原语；本方法将可重构性与变长边界联合优化。
- 相比 **AtomicVLA**（语义原子技能）：在需多阶段柔性物体协调的整理毛巾上胜出（34/50 vs 28/50）。

## 工程实践

- 多阶段任务中视觉相似阶段极易引起路由器来回抖动，必须配备跨专家切换保持的记忆（GRU）与低置信缩短执行步长的机制。
- 本工作用简单 65M MLP 专家即打赢更大动作头，表明数据按运动学一致性正确分区比单纯堆动作头容量更关键。

## 局限与风险

- RoboDojo 的 `Open` 维度成功率仅 1.58%，对未见任务规格泛化受限。
- 发现的技能目前缺乏显式语义目标接口，尚无法直接交给高层智能体按目标编排（作者列为未来方向）。
- 代码与权重尚未公开。

## 结论

**一句话总判：给多专家策略划地盘不能靠人类语义名词，而应同时看「轨迹行程几何像不像」与「同一个专家学不学得会」。**

1. **重构 + 模板缺一不可**：仅聚类不保可学性，仅重构易产生任意退化切分，$\lambda=0.1$ 平衡最优。
2. **紧凑技能数具有内生收敛性**：候选上限翻 3 倍到 12，活跃技能自动停在 5 个。
3. **无记忆路由是长程杀手**：跨阶段视觉混叠会让 MLP 路由器反复误切，GRU 记忆 + EM 细化带来近 +3 pp 长程增益。
4. **注意开源现状**：公众号所附 GitHub 仅含静态网页，不可直接当作代码基线拉取。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [VLA](../methods/vla.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [Discovery of Action Abstraction 论文全文归档（arXiv:2612.28315）](../../sources/papers/discovery-of-action-abstraction-arxiv-2612-28315.md)
- [项目页归档](../../sources/sites/discovery-of-action-abstraction.md)
- [GitHub 静态网站仓核查](../../sources/repos/discovery-of-action-abstraction.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [arXiv 原文](https://arxiv.org/abs/2612.28315)
- [项目网站与分段图谱](https://xiaolanliu.github.io/Discovery-of-Action-Abstraction/)
