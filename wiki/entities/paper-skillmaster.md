---
type: entity
project_id: skillmaster
arxiv: "2605.08693"
code: https://github.com/sduyangmin/Skill-Master
status: complete
updated: 2026-12-03
tags: [agent-skills, reinforcement-learning, language-models]
summary: "SkillMaster 让同一语言模型策略既执行任务又复盘编辑技能，并用保留探针比较编辑前后的效用。"
original:
  - ../../sources/papers/skillmaster_arxiv_2605_08693.md
sources:
  - ../../sources/papers/skillmaster_arxiv_2605_08693.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/reinforcement-learning.md
  - ./paper-memskill.md
---

# SkillMaster：在任务行动中内化技能管理 | Toward Autonomous Skill Mastery in LLM Agents

## 一句话定义

SkillMaster 训练一个语言模型策略先执行任务、再判断应新增、修改还是保留技能，用同一组保留任务估计技能编辑前后的实际差异。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 正式强化学习前的冷启动监督训练 |
| GRPO | Group Relative Policy Optimization | 在同一输入的一组采样结果中估计相对优势 |
| SR | Success Rate | 成功回合比例；WebShop 另有连续得分 |

## 为什么重要

拟定一个看起来合理的技能，不等于它会帮助下次执行。只用当前回合的成功奖励难以区分任务动作本身的质量与技能修改对未来的收益。论文把这两个目标明确拆开。

## 核心机制与流程

回合行动时检索技能；结束后，策略根据任务反馈和轨迹选择新增、更新或保持。训练时在保留的同类任务上用原技能库和临时修改版各运行一次；失败计零，成功越快越好，另外汇总多个探针上改进方向是否一致。只有正效用修改在训练中进入技能库。DualAdv-GRPO 分别以组内的行动奖励和技能奖励归一化，再按 token 类型赋权、合并到同一优化目标。评测时没有相同效用反馈门禁，合法编辑可持久化，不能把训练的保障直接套到部署。

```mermaid
flowchart LR
    B["当前技能库"] --> A["任务策略执行并记录回合"]
    A --> R["同一策略复盘：新增、更新或保持"]
    R --> P["在同类保留任务上对照新旧技能库"]
    P --> U["技能效用奖励"]
    P -->|"训练时仅接受正效用修改"| B
    A --> T["任务奖励"]
    U --> G["DualAdv-GRPO：分流归一再合并"]
    T --> G
    G --> A
```

## 源码运行时序图

固定提交上的公开沙箱实验入口见 [官方仓库](https://github.com/sduyangmin/Skill-Master/tree/fae462207d36712e0334c2a45d7c99e634031947)。下图为 ALFWorld 实现的静态核对，不是线上系统设计。

```mermaid
sequenceDiagram
    participant S as run_alfworld_skill_tool_rollout.sh
    participant V as verl.trainer.main_ppo
    participant R as rollout_loop.py
    participant U as skill_utility_reward
    S->>V: 启动已配置的 ALFWorld 训练
    V->>R: 通过训练器启动任务 rollout
    R->>R: 回合结束后追加技能管理轮
    R->>U: 计算探针对照效用并门控编辑
    U-->>R: 工具结果与效用
    R-->>V: 随批次返回训练信号
```

## 实验与评测

论文 v3 表 1 以 Qwen2.5-7B-Instruct 为底座，报告三次独立运行平均值：ALFWorld 成功率 98.7%（SkillRL 89.9%，+8.8 个百分点），WebShop 成功率 82.0%（SkillRL 72.7%，+9.3 个百分点）。WebShop 得分 95.0 不等于成功率。表 2 另含 SearchQA 多数据集结果；总体 48.0% 与 SkillRL 47.1%，不是所有子任务都领先。§3.6 的 ALFWorld 成本对照显示，启用效用管理每步训练由 12.13 分钟到约 16.00 分钟（+31.9%）。

## 与其他工作对比

[MemSkill](paper-memskill.md) 让专职控制器选记忆写入技能，让固定设计器定期编辑记忆技能库；SkillMaster 的行动与技能复盘由同一个策略执行，优化信号按任务与技能分流。两者都保留可读技能库，但并非同一类记忆与控制系统。

## 工程实践

对照时固定未编辑的技能库与样本、记录两版差值，同时追踪被编辑后反而失败的探针。不用成功样例推断净效用；也不要将固定任务家族下的探针迁移等同于开放环境的长期稳健性。

## 局限与风险

探针依赖预定义的任务分组，复跑成本会随回合长度与修改频率增加；当前实验不是实体机器人或真实购物环境。发布包含训练入口和监督数据，未验证可直接下载完整模型权重或运行训练。在固定提交中，README 示例指向的初始技能库路径与 ALFWorld 探针 JSON 路径没有随仓库检出，不能视为开箱即跑。

## 结论

结果支持在结构化任务中直接给技能维护提供反馈；真正的增量不只是增加一轮复盘，而是将后续任务的对照效用用来训练编辑决策。

## 关联页面

- [智能体技能封装](../methods/agent-skill-packaging.md)
- [强化学习](../methods/reinforcement-learning.md)

## 参考来源

- [论文与官方仓库核验](../../sources/papers/skillmaster_arxiv_2605_08693.md)

## 推荐继续阅读

- [SkillMaster 论文全文](https://arxiv.org/html/2605.08693v3)
