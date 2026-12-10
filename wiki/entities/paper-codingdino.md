---
type: entity
project_id: codingdino
arxiv: "2611.40817"
project: https://skywalker-yqz.github.io/CodingDINO/
code: https://github.com/Skywalker-yqz/CodingDINO
status: complete
updated: 2026-12-04
tags: [paper, vision-to-code, agentic-rl, 3d-reconstruction, visual-representation]
summary: "CodingDINO 让视觉语言模型经由写代码、执行渲染、对照目标与修订的多轮强化学习重建图像和视频，并用可编辑程序表达重建结果。"
original: ../../sources/papers/codingdino_arxiv_2611_40817.md
sources:
  - ../../sources/papers/codingdino_arxiv_2611_40817.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/coding-agent-verification-loops.md
---

# CodingDINO：用智能体强化学习把视觉内容重建为程序 / CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning

## 一句话定义

用渲染结果训练模型把图像或视频写成可执行、可编辑的图形程序，而不只在推理时反复修图。

## 英文缩写速查

| 缩写 | 含义 | 本文作用 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 学习已验证的教师交互轨迹 |
| GRPO | Group Relative Policy Optimization | 根据同题多条轨迹的相对终局奖励更新模型 |
| SVG | Scalable Vector Graphics | 一类可编辑矢量输出 |
| AF / MF | Appearance Fidelity / Motion Fidelity | Code2Video-Compass 的外观与运动保真指标 |

## 为什么重要

可执行表示能将图中的部件、布局和动画参数变成可单独修改的代码。但同一外观可由许多种程序产生，渲染相似不等于物体坐标、结构或物理参数正确。

## 核心原理

1. 输入为图像或视频、输出格式和匹配的渲染条件。统一 harness 支持 SVG、HTML、Three.js、Blender 等，根据任务返回渲染或诊断。
2. 从 Qwen3.8-27B 起步，先用 DeepSeek-V4.1-Flash 生成并通过执行检查的轨迹做 SFT，再用在线多轮轨迹做 GRPO。
3. 无有效提交或完整渲染时终局奖励为零；有效提交按匹配帧平均。DINOv2-L 与 DINOv3-L 比较外观，Three.js 与 Blender 另加入单独归一化的相对深度，不能当绝对尺度。
4. CodingDINO-Single 用同一最终权重，不看渲染反馈便直接写出程序；不是单独训练的轻量模型。

```mermaid
flowchart LR
  target["目标图像或视频"] --> teacher["验证教师交互轨迹"]
  teacher --> sft["监督微调"]
  sft --> agent["在线生成与修订程序"]
  agent --> render["隔离执行与渲染"]
  render -->|画面与诊断| agent
  render --> reward["有效性门控与终局视觉一致性"]
  reward -->|GRPO| agent
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as prepare_sft.sh + train_sft_h800.sh
    participant R as train_rl.sh (GRPO)
    participant I as ./v2c infer
    participant B as research/vision2code_bench/scripts/score_worker.py
    S->>R: 从 SFT 视觉代码生成数据训练初始化多模态权重后进入 Agentic RL（GRPO）
    R->>I: 导出推理模型经命令行 ./v2c infer 执行多步渲染—修正编码循环
    I->>B: 将生成网页/图表代码送入 score_worker.py 自动编译截图并量化视觉保真评分
```
上述时序依据 `Skywalker-yqz/CodingDINO` 仓库 `research/vision2code_sft/`、`vision2code_agentic_rl/` 与 `vision2code_bench/scripts/score_worker.py`。

## 工程实践

- 代码提供本地客户端、分布式评测和训练编排。推理依赖外部 vLLM 与对应渲染器；显式核对模型路径及服务 ID，README 示例的 `--model` 字段不是本模型底座的证据。不要将发布脚本视作开箱即跑。
- 执行生成程序需隔离环境；做[代码智能体验证闭环](../methods/coding-agent-verification-loops.md)时版本化源码、相机和帧覆盖，不应只保存最佳截图。
- 将视觉程序转到[机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)前，另验尺度、关节、碰撞和接触，不直接作为仿真资产验收。

### 源码运行时序

固定提交的推理入口为 `v2c` → `tools/vision2code.py` → `scripts/infer.sh` → `run_inference.py`；多轮由 `agent.py` 的 `run_episode` 调用 `tools.py` 网关和 `backend.py`。

```mermaid
sequenceDiagram
  participant U as v2c infer
  participant R as run_inference
  participant A as run_episode
  participant M as vLLM
  participant T as 工具网关
  participant B as 渲染后端
  U->>R: 加载输入与配置
  R->>A: 运行样本回合
  loop 工具预算内
    A->>M: 提交输入及累计观察
    M-->>A: 返回工具调用
    A->>T: 调度编辑或渲染
    opt render
      T->>B: 执行当前版本
      B-->>T: 图像与诊断
    end
    T-->>A: 返回工具结果
  end
  A->>T: finish 验证当前提交
  A-->>R: 返回回合与产物
```

## 实验结果与对比

论文在 3DHarnessBench、CC-HARD、VFIG-Bench、AnimWeb-Bench、Code2Video-Compass 和 DrawAI-Bench 各选两项指标，12 项中 10 项列首且 3D 基准是主要例外。AnimWeb 的静态 CLIP 和速度指标分别为 0.915、0.371，对照 GPT-6 Astra 为 0.880、0.304。Single 平均保留多轮分数的 85.4%，这是分数比而非正确率。固定 90 对样本中，四次渲染预算平均 0.528M 对教师 2.635M token，不能换算为端到端时延。

## 局限与风险

不同基准的指标不可直接混合解释；部分外部基线来自原基准。用于衡量达到教师质量的 70 对样本经过筛选，不代表总体。公开权重和代码未在此复跑，也无真机或动力学验证证据。

## 结论

渲染闭环的收益部分被训练吸收到第一次生成中，后续迭代对动画和细节仍有价值。适合当作可编辑视觉表示入口，不是通过物理验收的世界模型。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [代码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [原文、代码与权重版本核对](../../sources/papers/codingdino_arxiv_2611_40817.md)
- [论文 HTML](https://arxiv.org/html/2611.40817v1) · [项目示例](https://skywalker-yqz.github.io/CodingDINO/)

## 推荐继续阅读

- [固定代码的部署和评测入口](https://github.com/Skywalker-yqz/CodingDINO/blob/288f5758c881455f054399db716e20729c413cca/README.md)
- [固定修订的公开权重](https://huggingface.co/Skywalker0410/CodingDINO/tree/58c4a638993b90bf7bcf1369577dea30aebb3926)
