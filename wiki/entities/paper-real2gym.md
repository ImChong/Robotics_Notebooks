---
type: entity
project_id: real2gym
arxiv: "2609.37089"
venue: "arXiv preprint, 2026"
project: https://real2gym.github.io/
code: https://github.com/real2gym/Real2Gym
tags: [paper, real2sim, sim2real, manipulation]
status: complete
updated: 2026-12-15
original:
  - ../../sources/papers/real2gym-arxiv-2609-37089.md
sources:
  - ../../sources/papers/real2gym-arxiv-2609-37089.md
  - ../../sources/repos/real2gym.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/sim2real-transfer-workflow.md
  - ./gpt6-real2sim.md
summary: "以智能体编排视频场景重建、MuJoCo 接触验证和有效场景增广，并将仿真中得到的技能用于真机。"
---

# Real2Gym: Building Gyms from Videos, Bringing Skills to Robots · 从示范视频重建仿真工位并向真机迁移技能

## 一句话定义

从人或机器人的单视角或多视角视频出发，用 GPT-6 Astra 协调场景和动作重建，在 MuJoCo 核对交互，再把仿真试错所得的技能作为真机执行参考。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| MJCF | MuJoCo XML Configuration Format | 仿真模型及接触配置 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知识别特征空间中的画面距离，不衡量动力学 |
| SR | Success Rate | 在给定任务和预算下完成的比例 |

## 为什么重要

从视频复原可见几何，只解决「看起来像」。重建场景要能支撑抓、推、放等原交互，还要检查接触和任务结果；同一场景的增广也必须重新评估，不能沿用原轨迹的通过结论。

## 核心机制

先用几何与实例信息定位相机、物体和机器人，补齐资产并复核关键帧。随后恢复或重定向动作，迭代修正明显失配并在 MuJoCo 做原生仿真。对通过的场景，可改变几何、摆放与外观再适配动作。仿真执行经验还能提炼成物体相对的动作规则、前置条件和完成判断，由后续智能体结合当前观测使用，而不是直接在真机重放仿真关节轨迹。

```mermaid
flowchart LR
    A["示范视频与目标机体"] --> B["重建 Blender 场景并核对关键帧"]
    B --> C["恢复或重定向动作"]
    C --> D["MuJoCo 接触和任务验证"]
    D -->|失败| B
    D -->|通过| E["场景增广并重新验证"]
    D --> F["提取技能供闭环执行参考"]
```

## 实验与评测

论文分开比较重建质量、仿真闭环策略和真机任务。正文结论给出，仿真中加入累积技能后作者报告 91.7% 成功率，策略执行 token 相对直接使用 GPT-6 Astra 少约 77%。这是特定任务与比较预算，不是重建准确率、推理延迟或总系统成本。真机表 3 为四项 Franka 任务、每方法每项 10 次；盘子上架的技能复用示例从无技能的 0% 到 100%，不是所有任务都达到 100%。

## 与其他工作比较

Real2Gym 将重建产物用于闭环决策和技能复用；[GPT6-real2sim](./gpt6-real2sim.md) 用三个已录制案例追踪视频拟合和接触复演的边界。两项目没有共用可直接比较的成功率协议。

## 工程实践

主仓库的公开脚本核对证据，不自动完成几何重建或判定接触物理正确。固定提交中的 `check_review_gate.py` 读取 JSON，检查场景及图像哈希、帧和视角覆盖、必答问题和阻塞项，再调用 `evidence_checks.check_scope`；执行智能体另见 R2G_Agent。

```mermaid
sequenceDiagram
    participant C as 审查 CLI
    participant G as check_review_gate.check
    participant F as 候选 JSON 和证据文件
    participant S as evidence_checks.check_scope
    C->>G: 记录路径与阶段
    G->>F: 校验哈希、帧视角覆盖和问题状态
    G->>S: 校验阶段与证据绑定
    S-->>G: 检查结果或报错
    G-->>C: JSON 结果与退出状态
```

## 局限

标定不一致可导致重影或分层；按阶段写控制代码会损失局部细粒度反馈。真机验证仅限 Franka 与平行夹爪。支持单视角输入不表示任意单目片段都能恢复被遮挡接触和真实物理参数。未运行重建、训练或真机。

## 结论

把模型、轨迹、视频比较与任务通过证据绑定，比单独保存好看的重建画面更有复现价值。

## 关联页面

- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [论文](https://arxiv.org/abs/2609.37089v2) · [项目页](https://real2gym.github.io/) · [重建仓库](https://github.com/real2gym/Real2Gym) · [执行智能体](https://github.com/real2gym/R2G_Agent)

## 推荐继续阅读

先读正文重建方法、表 1 与真机表 3，再看证据门禁和原生物理执行说明。
