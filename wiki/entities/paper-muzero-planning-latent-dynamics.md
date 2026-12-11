---
type: entity
project_id: muzero-planning-latent-dynamics
tags: [deepmind, paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
arxiv: "1911.08265"
summary: "MuZero（具身世界模型六路线专题）：只学树搜索需要的奖励/策略/价值，不必还原真实画面。"
original: ../../sources/papers/muzero_arxiv_1911_08265.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
  - ../../sources/papers/muzero_arxiv_1911_08265.md
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-planning.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
doi: 10.1038/s41586-020-03051-4
---

# MuZero：用学习到的模型规划 Atari、围棋、国际象棋与将棋 / Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model

## 一句话定义

只学树搜索需要的奖励/策略/价值，不必还原真实画面。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MCTS | Monte Carlo Tree Search | 在潜状态中展开候选、估值并回传 |
| VE | Value Equivalence | 比较指定策略和函数集合上的 Bellman 更新 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **规划主导型**：预测结果被用于 **执行时在模型中试走，外部规划/验证裁决动作。**
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 流程总览

```mermaid
flowchart TD
  O["过去观测 o_1..o_t"] --> H["representation h_θ：编码为根隐状态 s_0"]
  H --> S0["s_0"]
  S0 --> F["prediction f_θ：输出策略 p_k 与价值 v_k"]
  S0 --> G["dynamics g_θ(s_{k-1}, a_k)：输出即时奖励 r_k 与下一隐状态 s_k"]
  G --> F
  F --> M["MCTS：在隐状态空间展开假想轨迹"]
  G --> M
  M --> PI["搜索策略 π_t 与搜索价值 ν_t"]
  PI --> A["采样动作 a_{t+1} ~ π_t，与环境交互"]
  A --> E["轨迹：观测、奖励 u、搜索策略、搜索价值"]
  E --> T["构造目标：n 步 bootstrap 价值 z_t，观测奖励 u，搜索策略 π"]
  T --> L["联合损失 l_r + l_v + l_p + L2，对 K 步假想展开端到端训练"]
  L -.更新 θ.-> H
```

图依据：论文 §3 / Fig.1

### 作者伪代码的执行时序

```mermaid
sequenceDiagram
  participant Game as 真实环境
  participant Driver as play_game
  participant Search as run_mcts
  participant Net as 隐模型
  Game-->>Driver: 当前观测与根节点合法动作
  Driver->>Net: initial_inference
  Net-->>Driver: 根隐状态和动作先验
  Driver->>Search: 按预算搜索
  loop 每次模拟
    Search->>Search: 按价值、先验和访问数走到叶子
    Search->>Net: recurrent_inference
    Net-->>Search: 下一状态、奖励、策略与价值
    Search->>Search: 扩展叶子并回传价值
  end
  Search-->>Driver: 根动作访问统计
  Driver->>Game: 执行所选动作
  Driver->>Driver: 保存搜索统计用于训练
```

时序按 arXiv 源包的 `anc/pseudocode.py` 核对；网络与环境中有占位实现，不是可直接复现论文的训练仓库。

## 工程实践

复现时先固定动作空间和训练数据量，再分别改变执行期搜索预算与训练期搜索预算；单记总分会混淆这两类收益。若迁移到机器人，先用回放对照直接策略与有限预算搜索，检查候选排序是否在未见初始状态上仍可靠，另测最坏周期和超时回退。用同一底层闭环控制器做比较，不把搜索本身当作接触控制器。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 项 | 内容 |
|----|------|
| 机构 | 谷歌 DeepMind（Google DeepMind） |
| 作者 | Julian Schrittwieser、Ioannis Antonoglou、Thomas Hubert 等 |
| **路线** | 规划主导型 |
| **出处** | [arXiv:1911.08265](https://arxiv.org/abs/1911.08265) |
| **文内角色** | 只学树搜索需要的奖励/策略/价值，不必还原真实画面。 |

## 结论

**MuZero 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **规划主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **Atari（§4、表 S1）：** 57 个游戏中，按作者协议在 42 个上超过 R2D2。论文默认每次决策搜索 50 次并重复执行选定动作 4 帧；这是指定预算的游戏结果，不是样本受限的真机结果。
- **棋类（图 2）：** 报告与 AlphaZero 相当的棋类表现；棋类比较默认每步 800 次模拟。真实环境仍可提供根节点合法动作，后续树内转移、价值和终局处理不调用精确规则模拟器。
- **预算消融（图 3）：** 增加搜索预算在围棋和 Atari 的收益不同，不能假设减小预算时性能必然平滑下降。
- **后续实证：** He 等人在 Cart Pole、确定性 Lunar Lander 和 Atari Breakout 上发现模型对训练策略不常访问的分支评价较弱，策略先验有助于减少此类搜索；这不是对所有任务的理论不可能性结果。

## 与其他工作对比

- **同路线邻接工作**（综述 **规划主导型** 段）：[PlaNet](./paper-planet-latent-dynamics.md)、[TD-MPC2](./paper-td-mpc2.md)、[Visual Foresight](./paper-visual-foresight-latent-mpc.md)。
- **对照要点**：MuZero 不以观测重建为训练目标；重建可能占用模型容量，也可能保留遮挡、接触或迁移到新目标所需的信息。应针对下游任务对比，不以有无重建判断优劣。
- **跨路线区分**：规划主导型的闭环职责是「执行时预测后果、由外部规划或验证裁决动作」；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 局限与风险

奖励、价值和策略的训练目标不保证还原接触、几何或状态转移。形式上的价值等价只约束指定集合上的 Bellman 更新，不是任意未见轨迹的回报保证。原论文没有真机实验，迁移时要把执行时延、合法性与安全验收视为独立问题。

## 关联页面

- [深蓝具身智能：从 MuZero 到机器人搜索规划](article-shenlan-muzero-embodied-planning.md)

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [规划主导型 分类 hub](../overview/embodied-wm-route-planning.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)
- [Model-Based RL（基于模型的强化学习）](../methods/model-based-rl.md)：对照基于隐空间动力学模型进行树搜索规划与策略优化的 Model-Based RL 范式。

## 参考来源

- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- [arXiv v2 一手论文核读归档](../../sources/papers/muzero_arxiv_1911_08265.md)

## 推荐继续阅读

- [arXiv:1911.08265](https://arxiv.org/abs/1911.08265)
- [价值等价原论文](https://arxiv.org/abs/2011.03506)
- [What model does MuZero learn?](https://arxiv.org/abs/2306.00840)
