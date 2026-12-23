---
type: entity
project_id: aurorua
arxiv: "2612.31345"
project: https://auro-rua.github.io/
status: complete
updated: 2026-12-22
tags: [paper, robotics, ntu, ace-robotics]
summary: "把失败回放到真正出错的那一轮，用审查提示引导重试，再用去掉提示的成功轨迹微调。"
original:
  - ../../sources/papers/aurorua-arxiv-2612-31345.md
sources:
  - ../../sources/papers/aurorua-arxiv-2612-31345.md
  - ../../sources/sites/aurorua-project.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
---

# AuroRUA：从失败回合续跑训练机器人使用代理 / AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning

## 一句话定义

把失败回放到真正出错的那一轮，用审查提示引导重试，再用去掉提示的成功轨迹微调。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具观察和执行机器人任务 |
| ReF²T | Reflective Fine-Tuning | 由审查代理引导失败回合续跑 |
| IK | Inverse Kinematics | 将目标末端位姿映射到可用关节解 |

## 为什么重要

难任务从初始状态盲采样时，有价值的纠错轨迹很少；在仿真保存上下文和状态，能集中采样潜在纠错点。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 南洋理工大学 S-Lab、ACE Robotics |
| 作者 | Rui Li、Zexin He、Chengkai Jin、Zhi Hou、Xingang Pan |
| 版本 | [arXiv:2612.31345v1](https://arxiv.org/abs/2612.31345v1) |
| 项目主页 | [官方页面](https://auro-rua.github.io/) |

## 核心原理

感知提供直接像素查询、区域探测和 SAM 3/Contact-GraspNet 等备选路径；执行可选脚本工具或 π0.5。先让教师用多种工具生成示范，部分回合做随机工具丢弃。审查代理用仿真状态、采样画面、文本轨迹定位根因回合，恢复快照，每次失败续跑 3 次。过滤包含特权、未来细节或精确动作的反思，仅收成功的重试；反思文字用于采样而不进入微调输入。

### 流程总览

```mermaid
flowchart TD
  A["教师示范训练初始代理"]
  A --> B["收集失败回合"]
  B --> C["审查定位出错轮次"]
  C --> D["恢复快照并提示重试"]
  D --> E["筛选成功回放并去提示微调"]
```

## 工程实践

在仿真保存决策前的场景快照、工具输入、实际回执和图像帧，便于重试同一失败点。实机缺深度时可改取同物体有效表面；IK 不可达时，论文使用不同姿态的备选工具而不是把原命令反复发给同一个求解器。真机版使用脚本动作与感知工具，没有调用 VLA 作为执行器。

## 评测与证据

LIBERO-PRO 四套件、Task/Position 均值 80.9%；ManiSkill3 以同 Franka 本体更换仿真和任务，39 变体各 10 种子为 53.8%。单 A800 响应平均 3.1 秒（直到收到完整工具调用，不含机械臂动作）。单臂 Piper 5 任务合计 17/25，双臂两任务各 7/10。

## 与训练基线对比

从同一个 SFT 初始模型出发，初始表现为 77.1%，盲采 GRPO 为 78.1%，去反思的失败重放为 78.3%，带反思的 ReF²T 为 80.9%。两种失败重放的差值用于衡量这组设置中审查提示的贡献。

## 结论

- 先把失败样本中的多源证据对齐，再决定从哪个回合重试。
- 看无反思重放与有反思重放的差值，而非只看跨论文排行。
- 单、双臂真机试次和仿真成绩分别报告。

## 局限与风险

续跑依赖可恢复的仿真快照与特权状态审查，不是在线真机训练。项目页有 Code、Hugging Face、Dataset 按钮，实际资源为待发布占位；当前不能将标题里的开源表述当作公开下载。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [规划与反馈](../methods/agent-planning-feedback.md)

## 参考来源

- [论文全文与读到的范围](../../sources/papers/aurorua-arxiv-2612-31345.md)
- [官网归档](../../sources/sites/aurorua-project.md)

## 推荐继续阅读

- [相关一手技术资源](https://github.com/RoboTwin-Platform/RoboTwin)
