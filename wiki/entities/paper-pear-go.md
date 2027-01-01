---
type: entity
project_id: paper-pear-go
arxiv: "2612.29072"
project: https://czg1225.github.io/PEAR-Go-Project-Page/
code: https://github.com/czg1225/PEAR-Go
weights: https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO
dataset: https://huggingface.co/datasets/Zigeng/LIBERO-Atomic
status: complete
updated: 2027-01-01
tags: [robotics, robot-agent-harness, reinforcement-learning]
summary: "用比较容易验证成败的短子任务训练，再让同一代理串接完整操作，同时压缩跨子任务上下文。"
original: ../../sources/papers/paper-pear-go.md
sources:
  - ../../sources/papers/paper-pear-go.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/reinforcement-learning.md
---

# PEAR-Go：用原子任务与短推理训练 Robot-Use Agent / PEAR-Go: Learning to Use Robots Efficiently

[论文](https://arxiv.org/abs/2612.29072) · [项目主页 / 视频](https://czg1225.github.io/PEAR-Go-Project-Page/) · [官方代码](https://github.com/czg1225/PEAR-Go) · [模型权重](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO) · [数据集](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic)

## 一句话定义

用比较容易验证成败的短子任务训练，再让同一代理串接完整操作，同时压缩跨子任务上下文。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 通过工具控制和观察机器人 |
| RL | Reinforcement Learning | 用滚动试验的奖励更新代理 |
| GRPO | Group Relative Policy Optimization | 根据同组滚动的相对收益优化代理 |

## 为什么重要

长任务只给末尾的成败奖励，往往只有少数滚动提供有用的训练信号。先练短子任务，让信号更密，再核验完整任务是否得益。

## 方法与核心原理

沿示范中的夹爪事件切分原子任务，从不同进度初始化短轨迹，再加入长任务训练；限制推理长度，执行时清理已完成子任务的视觉历史和推理内容。

```mermaid
flowchart TD
  N0["示范按夹爪事件切段"] --> N1
  N1["短任务可验证强化学习"] --> N2
  N2["加入完整任务训练"] --> N3
  N3["执行时清理已完成子任务上下文"]
```

## 评测与对比

作者报告同基线对比，LIBERO 从 73.4% 提到 76.5%，推理 token 成本降低 78%。应分别记录 token、环境步数和墙钟时间。

### 原文补充核对

附录 C.1 区分了示范和训练监督：1,955 条示范用于恢复 10,492 个经过验证的起始状态，加上 2,000 个基准起始状态共 12,492 个；示范动作不进入强化学习损失。表 2 的 78% 指每回合生成 token 减少，不是延迟。表 3 另测上下文丢弃：LIBERO 每轮上下文 18.5k→10.8k、成功率 76.5%→76.2%；RoboLab 72.1k→22.3k、26.8%→24.9%。附录 B.3 的时延估算只计解码，不含预填充和执行。

## 结论

**用可重置、可验收的短任务提高强化学习信号密度，再用完整任务检验代理能否把各步接起来。**

1. 从示范的夹爪事件切分任务，并验证每个恢复的起点和子任务验收条件。论文以示范恢复初始状态，策略更新来自代理自己的滚动轨迹。
2. 分别记录每回合生成 token、环境步数和墙钟时延。表 2 的 78% 降幅只适用于 LIBERO 上每回合生成的 token 数。
3. 对上下文丢弃做单独的开关对照，同时看成功率和每轮输入规模。表 3 的 LIBERO 与 RoboLab 在这一项上的取舍不同。

## 工程实践

比较上下文丢弃开关时用相同的模型目录、评测回合和生成预算。分开读取成功率、生成 token 和每轮上下文规模。

**先验收环境，再跑模型。** [LIBERO-Atomic 作者数据卡](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic) 发布的是 12,492 个起始状态和验收条件，不是等量动作轨迹。默认表格约 7.51 MB，和约 5.03 GB 的相机图像包分开。HF Viewer 显示两配置各 12,492 行（合计 24,984 行），它们对应相同起点集合，并非独立任务翻倍。作者的 `examples/check_install.py` 用已知动作在 CPU 上覆盖 64 个起点，不需要模型。建议先分别核验空手与已持物两种复位：例如 `demo:libero_spatial/0/demo_6/t45` 是已经夹住碗的状态；仅恢复 `sim_state` 不够，还要恢复夹爪命令并重设臂控制器目标。原生夹爪命令 +1 表示闭合；高层 `AtomicEnv.act` 的宽度增量为正表示张开，0 表示保持，不能混用。该数据没有留出划分，2,000 条 `trial` 起点来自标准 LIBERO 评测，不应算作未见起点。本页未实际运行这项物理检查。2027-01-01 实际下载并用 PyArrow 审计固定版本 starts 表，SHA-256 与 HF LFS OID 一致：12,492 个唯一 ID，其中 demo 10,492（来自 1,955 条不同示范）、trial 2,000；grasp/place/unary 分别 5,872/5,733/887，覆盖四个任务套件共 40 个 suite/task 组合。31 个 Parquet 物理叶列对应 25 个逻辑列；未下载 frames 图像分片，未执行环境、策略或训练。

## 源码运行时序图

下图静态核对了 README 的 LIBERO 快速评测路径。[评测入口](https://github.com/czg1225/PEAR-Go/blob/2b632a87d446967cde7e0c048580b73ee248971c/examples/pear_go/eval.sh) · [评测运行器](https://github.com/czg1225/PEAR-Go/blob/2b632a87d446967cde7e0c048580b73ee248971c/pear/eval/embodied.py)

```mermaid
sequenceDiagram
  participant CLI as examples/pear_go/eval.sh
  participant Recipe as examples/eval/eval_libero.sh
  participant Eval as pear.eval.embodied
  participant Rollout as 代理循环与 LIBERO 环境
  CLI->>CLI: 选取待评测回合并启动 Ray
  CLI->>Recipe: 传入回合清单与模型目录
  Recipe->>Eval: 用 Hydra 参数启动评测
  Eval->>Eval: 由 EmbodiedEvaluationRunner 构建评测器
  Eval->>Rollout: 按会话配额提交回合
  Rollout-->>Eval: 返回已完成的 rollout
  Eval->>Eval: 写入回合 JSONL 与汇总 JSON
  Recipe-->>CLI: 返回评测状态
  CLI->>CLI: 聚合本次评测的各分段结果
```

## 局限

依赖可用的切分、初始化及子任务验收。 token 降幅不是闭环延迟降幅，不能据此外推真机。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [Reinforcement Learning](../methods/reinforcement-learning.md)

## 参考来源

- [官方代码及评测配方](https://github.com/czg1225/PEAR-Go)
- [27B LIBERO 权重与文件树](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO/tree/076dae2)：两份 safetensors 合计 55,635,071,320 B（约 55.64 GB / 51.81 GiB），压低生成 token 不等于压低权重体积。模型卡标注 Apache-2.0；LIBERO-Atomic 数据卡标注 CC BY 4.0，配套代码按数据卡为 Apache-2.0。未下载权重、未验证 8 GB 显卡部署。

- [原文与源码核对记录](../../sources/papers/paper-pear-go.md)

## 推荐继续阅读

- 将表 2 的长任务成绩和生成成本、表 3 的上下文消融与附录 C.1 的起点构造对照阅读。[作者原文 v1](https://arxiv.org/abs/2612.29072v1)
