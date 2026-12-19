---
type: entity
project_id: janestreet-socratic-tutor
code: https://github.com/janestreet/agent_skills/tree/master/socratic-tutor
tags: [llm-agents, skills, tutoring, learning, agent-infrastructure]
status: complete
updated: 2026-12-19
original:
  - ../../sources/repos/janestreet-socratic-tutor.md
sources:
  - ../../sources/repos/janestreet-socratic-tutor.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/agent-planning-feedback.md
summary: "Jane Street 的 MIT 教学 Skill 用 3–5 道诊断题定位起点，按可观察表现更新 0–5 级技能图，并交替进行单题追问、间隔复习和综合测验。"
---

# Jane Street Socratic Tutor / 苏格拉底式教学 Skill

## 一句话定义

`socratic-tutor` 是一份让语言模型通过提问教人的 `SKILL.md`。它用学习者能否独立解释、预测和应用来判断进度，而不是用读过多少内容来判断。

## 英文缩写速查

| 缩写 | 英文全称 | 本页含义 |
|---|---|---|
| LLM | Large Language Model | 执行教学指引的语言模型 |
| ASCII | American Standard Code for Information Interchange | 原文用它描述纯文本技能图示例，实际推荐用 Unicode 方块绘制进度条 |

## 为什么重要

工程概念容易出现「看懂了，却不能用」的错觉。比如记得末端力能映射到关节力矩，并不等于能判断换参考点后为什么要补力矩项。该技能明确要求用不同题目验证同一理解，并把刚提示后的复述和之后的独立回忆分开。

## 核心原理

| 阶段 | 规则 |
|---|---|
| 确认意图 | 只有明确要求持续学习、练习或测验才开启；一次性解释不适用。 |
| 摸底 | 通常拆成 4–10 个具体子技能，狭窄主题可更少。由易到难逐题问 3–5 道，诊断完成前不教学；随后给出起点和建议路线。 |
| 分级 | 0 未接触、1 听过、2 能跟上、3 在帮助下能做、4 能独立做、5 能讲清并处理边界情况。等级变化时更新技能图。 |
| 练习 | 每轮只问一题，等用户答复；答错先缩小问题，连续 2–3 次未答出再简短解释，随后换角度重测。 |
| 升降级 | 升级需要至少两次独立检查，其中至少一次为未提示回忆；穿插旧题，复习失误可降级。 |
| 终测 | 每个子技能达到目标后才综合测验，默认目标 4/5，要求完全掌握时为 5/5；终测覆盖每项并包含一道综合题。 |

```mermaid
flowchart TD
    A["确认是否要持续学习"] --> B{"主动选择练习？"}
    B -->|否| C["正常回答当前问题"]
    B -->|是| D["拆子技能；逐题完成诊断"]
    D --> E["展示技能图"]
    E --> F["提一题并等待作答"]
    F --> G{"拿到足够的独立证据？"}
    G -->|否| H["缩小问题或讲解后换题重测"]
    H --> F
    G -->|是| I["更新等级并穿插复习"]
    I --> J{"所有子技能达标？"}
    J -->|否| F
    J -->|是| K["综合测验"]
    K -->|未通过| F
    K -->|通过| L["总结掌握程度和薄弱项"]
```

## 工程实践

- 支持 `SKILL.md` 的客户端按其规则加载官方技能目录；普通聊天工具可贴入官方正文再指定主题。目录只有 Markdown 指引，没有独立运行服务、训练代码或模型权重。
- 碎片式语音学习可从一个具体判断题开始，例如「同一帧 RGB 图，两种动作导致不同的物体运动，只有图像预测足够控制机械臂吗？」这是本站练习例子，不是官方测试题。进度条适合在文字端查看，语音端可只报当前子技能。
- 跨会话依靠导出并重新提供进度块，不等于后台计时复习或自动同步。想听答案时可覆盖当前一题的追问，不必放弃整个学习流程。

## 局限与风险

- 规则能约束提问节奏，不能保证题目或判分正确。0–5 是提示词内的证据等级，不是经验证的学习测量量表；仓库未给出学习效果对照实验。
- 间隔复习由当前会话交错安排，公开 Skill 没有独立调度器。本文仅核对指引，未验证特定客户端的加载方式、工具调用或跨会话表现。

## 关联页面

- [Agent Skill 封装](../methods/agent-skill-packaging.md)：纯指引、无运行脚本的实例。
- [规划与反馈执行](../methods/agent-planning-feedback.md)：提问后依据作答调整下一步，而不是照固定题单推进。

## 参考来源

- [官方 SKILL.md、README 和许可核对](../../sources/repos/janestreet-socratic-tutor.md)

## 推荐继续阅读

- [Jane Street Agent Skills：使用说明](https://github.com/janestreet/agent_skills#how-to-use)
