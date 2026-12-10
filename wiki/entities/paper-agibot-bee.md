---
type: entity
project_id: agibot-bee
arxiv: "2609.27450"
project: https://genie-universal-algorithm.github.io/BEE/
venue: AAAI 2027
status: complete
updated: 2026-12-10
tags: [paper, agibot, vla, reinforcement-learning, manipulation, residual-policy]
summary: "BEE 用人工纠正的逐动作维度分布约束冻结 VLA 上的残差强化学习，保留一致纠正并放宽高方差维度。"
original: ../../sources/papers/agibot_bee_arxiv_2609_27450.md
sources:
  - ../../sources/papers/agibot_bee_arxiv_2609_27450.md
related:
  - ../methods/residual-policy-learning.md
  - ../methods/action-chunking.md
  - ../concepts/safe-real-world-rl-fine-tuning.md
---

# BEE：用逐维人工纠正约束 VLA 真机强化学习 | BEE: Intervention-Adaptive Real-World Reinforcement Learning with Vision-Language-Action Models

## 一句话定义

BEE 在冻结的任务 VLA 提议上学习残差，不把人工接管当作整块模仿目标，而是用预测的纠正均值和方差决定哪些动作维度应该更接近人。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BEE | BEyond Expert imitation | 本文的干预自适应后训练框架 |
| VLA | Vision-Language-Action | 从视觉、指令与本体信息提议动作块 |
| RLT | RL Tokens | 使用冻结 VLA 潜在 token 的对照路线 |
| DSRL | Diffusion Steering via Reinforcement Learning | 通过扩散策略噪声空间做在线优化的对照 |

## 为什么重要

末段插接失败不意味着整条技能都要重新学。[动作分块](../methods/action-chunking.md)和[残差策略](../methods/residual-policy-learning.md)能保留 VLA 已掌握的接近过程；对差异较大的纠正维度给策略自由度，则比复制整段接管更有可能找到其他有效动作。

## 核心原理

1. **冻结提议与状态接口。** π₀.₅ 先按任务做行为克隆，再和 RLT 式潜在 token 编码器一起冻结。actor 读提议、潜 token 和本体状态，输出可编辑动作维度上的残差。
2. **同时保存提议与人实际执行的动作。** 所有在线转移进回放；有接管的动作块另进纠正缓冲。只在纠正样本上拟合残差的对角高斯，学到纠正中心与每维方差。训练 actor/critic 从两池各取一半样本。
3. **分开何处收紧与何时收紧。** 马氏距离的逐维逆方差决定哪些维度拉得更紧；状态依赖乘子经对偶上升调节该状态的整体约束强度。策略同时最大化 Q、对基座提议保留二范数锚定。约束是基于训练数据的优化信号，不是硬件安全保证。
4. **仅部署冻结接口与残差 actor。** 训练用的 critic、纠正分布模型、乘子和探索噪声不参与评测推理。充电任务示例每步 16 维、块长 10，但 RL 只可编辑被干预的一臂 7 个关节；不是整个双臂都交给残差。

```mermaid
flowchart LR
    F["冻结的任务 VLA 与 token 编码"] --> P["动作提议与状态"]
    P --> A["残差策略给出候选块"]
    A --> R["在线执行：可人工接管"]
    R --> B["回放：原提议、执行块和奖励"]
    B --> C["接管缓冲拟合逐维均值与方差"]
    B --> Q["块级 critic"]
    C --> L["马氏约束与状态依赖乘子"]
    L --> A
    Q --> A
    A --> T["评测：只用冻结接口与残差"]
```

## 评测与对比

| 论文表 I | BEE | RLT | DSRL |
|---|---:|---:|---:|
| 手机充电末段，真机 | 100.0% | 58.3% | 93.3% |
| 挂零食完整任务，真机 | 85.0% | 21.7% | 13.3% |
| 布料对齐末段，真机 | 90.0% | 73.3% | 31.7% |
| 摆碗完整任务，LIBERO-Pro 仿真 | 90.0% | 76.7% | 30.0% |
| 上述四项宏平均 | 91.2% | 57.5% | 42.1% |

- 每项三轮，每轮 20 次。每项真机训练总交互预算约 90 回合，BEE/RLT 约 20 回合做纠正种子、70 在线；仿真分别约 20 和 25。DSRL 没有纠正缓冲，改用额外在线回合。
- 平均训练接管控制步占比 BEE 30.5%，RLT 49.0%，含仿真。摆碗单项 BEE 27.4% 高于 RLT 26.2%；不能说每项都减少。RLT 在约三倍预算的充电实验报告 96.7%，并非表 I 对照条件。
- 作者项目页另报新增插头插入、双臂面板按压各 100/100；它们不是论文四项平均的一部分。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

按[真机 RL 验证](../concepts/safe-real-world-rl-fine-tuning.md)思路，分别记录原 VLA 提议、实际接管动作、相位切换、奖励判据与未干预时的结果。把整个循环的成功率和局部接触阶段的成功率分开看。布料的完成判据依赖视觉掩码 IoU，而不是和充电同一个奖励。

**源码运行时序图：不适用。** 截至 2026-12-09，作者站标注代码待发布，未核实可运行训练实现及权重。上面是论文流程，不是源码调用链，未执行仿真或真机。

## 局限与风险

任务各自微调、评测本体和干预协议有限，不能把逐维方差当作对其他操作者、机器人或操作安全的完整估计。不要将该 BEE 同旧文献中混合利用与探索的同名贝尔曼算子混同。

## 产业披露

[智元关于华天科技南京工厂的官方公告](https://www.agibot.com.cn/news/company/article-nbf38d)把 BEE 列为精灵 G2 料盘上下料并线的一项支撑技术。公告把 99.9% 起步和 99.999% 最终目标写成产线要求，未披露可核算的长期试验分母与实际达成率；不能用论文 91.2% 或这两个目标代替产线良率。

## 结论

BEE 的贡献是把人工接管变成随状态和动作维度变化的训练约束，而不是把操作员当作每一维都同样可靠的最优老师。

- 收集纠正时保留原提议，才可估计具体修了什么。
- 分开报告相同机器人时间预算、相同任务阶段和控制步接管指标。
- 工业应用要独立验收长时间连续运行、干预和恢复，不用论文平均替代。

## 关联页面

- [残差策略学习](../methods/residual-policy-learning.md)
- [动作分块](../methods/action-chunking.md)
- [安全真机 RL 微调](../concepts/safe-real-world-rl-fine-tuning.md)
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [论文全文、作者项目页与官方公告归档](../../sources/papers/agibot_bee_arxiv_2609_27450.md)

## 推荐继续阅读

- [论文全文（含附录）](https://arxiv.org/html/2609.27450v1)
- [作者项目页与演示](https://genie-universal-algorithm.github.io/BEE/)
