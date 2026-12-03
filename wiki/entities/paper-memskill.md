---
type: entity
project_id: memskill
arxiv: "2602.02474"
project: https://viktoraxelsen.github.io/MemSkill/
code: https://github.com/ViktorAxelsen/MemSkill
status: complete
updated: 2026-12-03
tags: [agent-memory, agent-skills, reinforcement-learning]
summary: "MemSkill 将如何写入与整理记忆拆成可复用技能，训练控制器按上下文选用技能，并用难例让技能库继续演化。"
original:
  - ../../sources/papers/memskill_arxiv_2602_02474.md
sources:
  - ../../sources/papers/memskill_arxiv_2602_02474.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/reinforcement-learning.md
  - ./paper-skillmaster.md
---

# MemSkill：让智能体学会如何记忆 | Learning and Evolving Memory Skills for Self-Evolving Agents

## 一句话定义

MemSkill 把「用户或任务的记忆」和「如何构建记忆的技能」分开维护，分别学习技能选择策略及技能库内容，而非反复微调整个语言模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 论文训练技能选择控制器时使用的策略优化思路 |
| L-J | LLM Judge | 用语言模型判定回答的质量，与字面 F1 分开报告 |
| SR | Success Rate | 任务成功率，用于 ALFWorld |

## 为什么重要

静态的插入、更新、删除和跳过能描述基本操作，但不规定多轮对话里该保留什么、何时合并。论文把这类可跨轨迹共享的过程知识放进独立技能库，避免把技能和某次会话的事实混作同一层。

## 核心机制与流程

控制器同时看当前 token 片段与当前轨迹检索出的旧记忆，对每条候选技能进行共享打分，选有序 Top-K。因为不设固定技能数目的输出头，新增技能无需更改网络宽度。固定执行模型按这个技能子集，在一次调用里输出本片段的结构化变更。下游任务分数训练控制器，代表性难例则送给独立设计器，用于诊断并修订或新增技能。论文的训练过程还保留可回退的技能库快照。

```mermaid
flowchart LR
    A["交互片段和本轨迹已有记忆"] --> B["控制器选 Top-K 记忆技能"]
    S["跨轨迹共享的技能库"] --> B
    B --> C["固定执行模型生成结构化记忆更新"]
    C --> D["本轨迹记忆库"]
    D --> E["下游问答或交互评测"]
    E -->|"任务奖励"| B
    E -->|"代表性难例"| F["固定设计器诊断与提议"]
    F -->|"修订候选及回滚"| S
```

## 源码运行时序图

基于 [官方仓库固定提交](https://github.com/ViktorAxelsen/MemSkill/tree/f65b797338033f4f9c34822f1810f9c2747e6022) 静态核对 LoCoMo 入口，未实际运行模型。

```mermaid
sequenceDiagram
    participant S as train_locomo.sh
    participant M as main.py
    participant T as OfflineTrainer
    participant C as PPOController
    participant X as Executor
    S->>M: 传入 LoCoMo 数据和训练配置
    M->>M: load_dataset 和 split_data
    M->>T: get_trainer 后调用 train
    loop 各轨迹的记忆构建
        T->>C: 按当前状态选择技能
        T->>X: 按技能提取并应用记忆变更
    end
    T-->>M: 控制器与技能库训练结果
    Note over M,T: 评测另有 eval_locomo.sh，文本推理入口为 infer_text_dataset_memories
```

## 实验与评测

| 指标（论文 v3，表 1、表 3） | LLaMA3.3-70B-Instruct | Qwen3-Next-80B-A3B-Instruct |
|---|---:|---:|
| LoCoMo L-J | 53.82 | 54.14 |
| LongMemEval-S L-J（从 LoCoMo 迁移） | 60.89 | 60.40 |
| ALFWorld 平均成功率 | 80.36% | 81.29% |

Qwen 实验复用 LLaMA 体系学出的技能，不等于证明所有模型均可迁移。表 3 在 LLaMA + LoCoMo 的 512-token 片段设定下，推理端调用数为 215，LightMem 为 685；统计包含提取及回答，不含评分调用或前期技能演化成本。片段大小也不是越大越好，在 1024 时 L-J 回落。

## 与其他工作对比

[SkillMaster](paper-skillmaster.md) 训练同一任务策略做动作并在回合后编辑程序性技能；MemSkill 的重点是记忆构建，训练的是选择控制器，而技能库修订由独立设计器完成。两者的 ALFWorld 数字不宜跨论文直接比较。

## 工程实践

分别核对写入、检索和回答三个阶段；没有读到正确旧记忆，并不必然说明该重写记忆技能。对个人或长会话部署，应单独检查保留期限、用户可查可删以及敏感信息误记；不能从基准准确率推导隐私保证。

## 局限与风险

研究集中在代表性对话及仿真交互基准，缺少长期部署证据。片段划分、评分器、检索质量和任务结构都会改变收益；ALFWorld 不是真机。公开训练和评测入口需另准备数据、依赖及模型服务，本次未复跑。

## 结论

这项工作增量是让可复用的记忆操作能被筛选和更新，而不只是延长上下文。部署判断要同时看跨任务迁移、调用成本和错误归因。

## 关联页面

- [智能体技能封装](../methods/agent-skill-packaging.md)
- [强化学习](../methods/reinforcement-learning.md)

## 参考来源

- [论文与官方仓库核验](../../sources/papers/memskill_arxiv_2602_02474.md)

## 推荐继续阅读

- [作者项目页](https://viktoraxelsen.github.io/MemSkill/)
