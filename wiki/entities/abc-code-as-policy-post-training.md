---
type: entity
project_id: abc-code-as-policy-post-training
tags: [repo, robot-use-agent, post-training]
status: complete
updated: 2026-12-15
summary: "Binh Pham 的 ABC-Sim 实验记录：用具备仿真真值的脚本教师合成代码轨迹，再做 SFT、在线 RL 与成功自采样。"
project: https://garden.binhph.am/articles/post-training-robot-use-vlm
code: https://github.com/pham-tuan-binh/abc-code-as-policy
repository_owner: pham-tuan-binh
original: ../../sources/blogs/binh-pham-post-training-robot-use-vlm.md
sources:
  - ../../sources/blogs/binh-pham-post-training-robot-use-vlm.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
  - ./paper-abc-scalable-behavior-cloning.md
---

# 机器人使用 VLM 后训练实录 | A Chronicle of Post-Training Robot-Use VLM

## 一句话定义

Binh Pham 在 ABC-Sim 中用脚本教师提供闭环代码示范，让 Gemma-4-26B-A4B 先能做出有效动作，再用在线强化学习和自己的成功样本改进。

## 英文缩写速查

| 缩写 | 英文全称 | 在本项目中的用途 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 模仿教师或自身成功对话轨迹 |
| GRPO | Group Relative Policy Optimization | 比较同一任务组中多次试验的得分 |
| VLM | Vision-Language Model | 看图和状态，输出计划与可执行代码单元 |

## 为什么重要

直接用终局奖励训练时，模型如果几乎每次都失败，组内就缺乏区分好坏的信号。本文把到达、接触、抓起、搬运和完整任务分别衡量，显示较简单的能力提升不自动转成完整任务成功。

## 核心原理

教师可以读仿真真值，但生成的学生轨迹需要通过图像与工具输出闭环校正。学生只在外壳里观察图像和机器人状态、移动与操作夹爪，不能直接读取教师特权状态。作者最后用模型在环境中自行完成的轨迹再做一次 SFT，并未测不经过 RL 就直接这样做的效果。

```mermaid
flowchart LR
  A["ABC-Sim 状态与任务"] --> B["脚本教师：产出闭环观测和代码"]
  B --> C["SFT 热启动"]
  C --> D["在线分组训练"]
  D --> E["采集自身成功轨迹再做 SFT"]
  E --> F["独立评测：到达与完整任务分开"]
```

## 源码运行时序图

依据固定提交的 [run.py](https://github.com/pham-tuan-binh/abc-code-as-policy/blob/71870913090cf5a0b6dfecede8a585e3b0da158e/run.py) 与 [pipeline/stages.py](https://github.com/pham-tuan-binh/abc-code-as-policy/blob/71870913090cf5a0b6dfecede8a585e3b0da158e/pipeline/stages.py) 静态核对。

```mermaid
sequenceDiagram
  participant U as 实验入口
  participant R as run.py
  participant S as pipeline.stages
  participant A as ABC-Sim 与模型服务
  U->>R: 选择阶段、profile 和输出目录
  R->>S: 按阶段分发并记录参数
  S->>A: 生成教师数据或启动闭环评测
  A-->>S: 返回回合记录及分数
  S-->>R: 汇总评测并写出运行记录
```

## 实验与评测

| 口径 | 作者报告 | 边界 |
|---|---|---|
| 到达子任务 | 5.3% → 52.2% → 56.5% → 61.8% | 200 个留出场景、3 个种子，分别对应基座、SFT、RL、自身成功样本 SFT |
| 完整任务 | 16.7%（336 次，42 个场景各 8 次） | 独立协议，必须由模型主动结束且任务完成 |
| 实机 | 双 YAM 示范包含成功与失败 | 无同分母的真机成功率；不能把 61.8% 移到真机 |
| 成本 | 作者按标价估约 37 小时、1,842 美元 | 不是实际账单；不含全部早期试错，不能跨平台外推 |

## 工程实践

使用同一外壳和成功判据，先记录基座是否能偶然成功及组内奖励变化；比较 SFT、RL 和回收成功轨迹时保留相同评测场景。公开 Space 有记录回放和脚本教师，不托管作者权重推理服务。

## 局限与风险

这是作者实验记录，不是 ABC 基准本身。验证范围仅是部分任务与被测场景。仓库代码 Apache-2.0，Gemma 权重与第三方数据各用自身条款，不能一概视为 Apache-2.0。本次未下载模型或执行仿真。

## 关联页面

- [机器人使用智能体](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [ABC 基准原论文](./paper-abc-scalable-behavior-cloning.md)

## 参考来源

- [作者原文](https://garden.binhph.am/articles/post-training-robot-use-vlm)
- [数据](https://huggingface.co/datasets/binhpham/abc-code-as-policy) · [模型](https://huggingface.co/binhpham/gemma-4-26B-A4B-abc-code-as-policy) · [回放](https://huggingface.co/spaces/binhpham/abc-code-as-policy)
- [全文和代码核查记录](../../sources/blogs/binh-pham-post-training-robot-use-vlm.md)

## 推荐继续阅读

先看作者的 Evaluation 与 Cost，再对照仓库的训练指南和逐项评估报告，判断预算应该用在哪个阶段。
