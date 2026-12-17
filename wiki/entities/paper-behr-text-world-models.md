---
type: entity
project_id: behr-text-world-models
title_en: "Beyond State Consistency: Behavior Consistency in Text-Based World Models"
tags:
  - paper
  - world-model
  - agent-evaluation
  - reinforcement-learning
  - microsoft
  - dut
  - mbzuai
  - pku
status: complete
updated: 2026-12-17
arxiv: "2604.13824"
code: https://github.com/Ricardo-H/behr-wm
related:
  - ../methods/generative-world-models.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-worldtruth.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../../roadmap/depth-agentic-robotics.md
original:
  - ../../sources/papers/behr-text-world-models.md
  - ../../sources/repos/behr-wm.md
sources:
  - ../../sources/papers/behr-text-world-models.md
  - ../../sources/repos/behr-wm.md
summary: "BehR 让文本世界模型保留会改变下一步决策的信息，并用逐任务回放检验模型里的决策能否在原环境执行。"
---

# 超越状态一致性：文本世界模型的行为一致性

*Beyond State Consistency: Behavior Consistency in Text-Based World Models*

## 一句话定义

BehR 用冻结的参考智能体衡量「原环境中记录的下一动作」在预测状态里是否仍然同样合理，再用这个信号训练文本世界模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WM | World Model | 根据历史和当前动作预测下一条文本观测与完成信号 |
| BehR | Behavior Consistency Reward | 用同一个日志动作探测两种状态的行为差异 |
| GRPO | Group Relative Policy Optimization | 在同一提示词的候选组内比较奖励，更新世界模型 |
| EM | Exact Match | 预测观测与标注观测逐字一致的比例 |
| W2R | World Model to Real | 把世界模型中产生的动作序列放回原基准环境执行 |
| CR_pw | Pairwise Consistency Ratio | 原环境成功的任务中，W2R 也成功的比例 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Youling Huang、Guanqiao Chen、Junchi Yao、Lu Wang、Fangkai Yang、Chao Du、ChenZhuo Zhao、Pu Zhao、Qingwei Lin、Saravan Rajmohan、Dongmei Zhang |
| 机构 | 大连理工大学、微软、穆罕默德·本·扎耶德人工智能大学、北京大学 |
| 论文 | [arXiv:2604.13824v2](https://arxiv.org/abs/2604.13824v2)，2026-09-02 修订 |
| 发布范围 | [作者仓库](https://github.com/Ricardo-H/behr-wm)提供服务、评测和 4 个权重入口；未发布可运行的训练管线 |

## 为什么重要

一个模拟购物页面可以复现大部分文本，却漏掉唯一符合要求的商品。删掉多个无关商品反而可能不改变决策。单步文字相似度会把这两类错误的轻重排反。作者在表 1 的诊断中报告，BehR 给删除无关项和删除目标分别打 **0.763** 和 **0.100**；F1 重叠分则分别为 **0.803** 和 **0.961**。

## 核心机制

1. 从离线轨迹取以当前动作结尾的历史、原环境返回的观测、日志里的实际下一动作。WebShop 与 TextWorld 的训练样本分别为 4,321 和 6,000 个单步样本。
2. 同一个冻结的参考智能体（主实验为 Qwen3-8B）在原观测、预测观测下，对同一个日志动作分别计算 token 平均对数概率。训练用分数为 `exp(-abs(预测侧均值 - 原环境侧均值))`：把动作变得过难或过易都会扣分。不是让世界模型生成动作，也不是让参考智能体重训。
3. 从 Word2World 的监督微调权重起步，世界模型每个提示采样 5 条候选观测；GRPO 组内比较分数，只更新世界模型。原观测的分数可在候选间复用。

## 流程总览

```mermaid
flowchart LR
  H["离线交互历史与当前动作"] --> W["世界模型采样候选观测"]
  H --> R["冻结参考智能体"]
  W --> R
  S["原观测与日志中的下一动作"] --> R
  R --> D["同一动作在两种观测下的对数概率差"]
  D --> G["对称奖励与组内相对优化"]
  G -->|仅更新世界模型| W
```

## 源码运行时序图

仓库固定在 [83ca18c](https://github.com/Ricardo-H/behr-wm/tree/83ca18c4049993025a6da786e258982b268774e4)。下图是已发布的 WebShop **评测**，不是论文中的训练管线。

```mermaid
sequenceDiagram
  autonumber
  participant A as interact_with_wm.py
  participant W as WorldModel.step
  participant F as 逐任务 JSON
  participant P as cal_wm2real.py
  participant E as WebShop 环境
  participant M as analyze_pairwise_cr.py
  loop 任务结束或到达步数上限
    A->>W: 提交评测智能体当前动作
    W-->>A: 生成下一文本观测与完成信号
  end
  A->>F: 保存 WM 轨迹与成功标签
  P->>F: 按 item_id 读取日志动作
  loop 回放日志动作
    P->>E: 在相同任务实例执行记录动作
    E-->>P: 实际观测、结束条件与成功结果
  end
  P->>F: 写入 valid_on_real_env
  M->>F: 读取独立 Real 与 W2R 的逐任务结果
  M->>M: 以共同任务 ID 计算 CR 与 CR_pw
```

## 实验与评测

每个环境用 200 个留出任务；比较同一评测智能体在 **Real**（直接和原环境交互）、**WM**（和世界模型交互）、**W2R**（原环境回放 WM 动作）上的结果。总体 CR 是 W2R 与 Real 成功率的比值，任务没对齐也可能等于 1；CR_pw 只看 Real 原本成功的任务是否仍然成功。

| 原文结果 | 对照 → BehR | 读法 |
|---|---|---|
| WebShop，Qwen2.5-7B 世界模型，Qwen3-8B 评测智能体，表 3 | CR_pw 0.345 → 0.483；W2R 成功率 12.0% → 13.5% | 两项指标分母不同；0.483 不是总体成功率 |
| 同一世界模型配置，GPT-5 评测智能体，表 3 | TextWorld CR_pw 1.000 → 1.000；WebShop 0.730 → 0.740 | 接近上限时提升很小或没有 |
| TextWorld 代理评测，Qwen3-0.6B，表 5 | WM-only 假阳性 85/200 → 19/200 | 表 5 对比 WM 与 Real 标签；不要与表 3 的 W2R 成功率混算 |
| WebShop 前瞻，Qwen3-8B，表 6 | 无前瞻 14.5%；W2W 前瞻 24.0%；BehR 前瞻 25.5% | 主要增益来自加前瞻；同协议更换世界模型多 1.5 个百分点 |

## 与其他工作对比

- **对比文本重叠指标（F1 / EM）**：表 1 诊断显示，F1 重叠给「删除无关项」打 0.803、给「删除目标」打 0.961，将决策致命错误排在更轻位置；BehR 分别给出 0.763 与 0.100，优先保留会改变下一步动作的信息。
- **对比 Word2World（W2W）**：BehR 从 W2W 的监督微调权重起步，在 WebShop（Qwen2.5-7B 世界模型 / Qwen3-8B 评测智能体）将 CR_pw 从 0.345 提至 0.483（W2R 成功率 12.0% → 13.5%）；在 WebShop 前瞻设置中，同协议下 BehR（25.5%）比 W2W（24.0%）高 1.5 个百分点。
- **对比 [WorldTruth](./paper-worldtruth.md)**：二者均检验世界模型是否保真地支撑下游决策与失败复现，BehR 聚焦文本交互环境的 Real/WM/W2R 成对动作回放，WorldTruth 面向物理操作失败场景。

## 结论

这篇论文最值得复用的是区分「模拟看起来对」和「模拟导出的决策在原环境仍然有效」。

- 评测先对齐初始状态、任务 ID、成功判据和超时规则，再报告逐任务交集，不只比总体成功率。
- 把决策相关约束和装饰性内容做成两组对照扰动，验证指标能把更严重的错误排在前面。
- 规划实验分别报告引入前瞻的收益、替换模拟器的净增益和每步模型调用成本。

## 工程实践

- [发布说明](../../sources/repos/behr-wm.md)列出 4 个权重和评测数据版本。WebShop W2R 需要传入特定 WM 实验目录；固定源码把结果写入该目录下的 `valid_on_real_env/`，汇总时应显式指向实际输出。
- CPU 仅用三个合成任务测试了原仓库统计函数：Real 成功 {A, B}，W2R 成功 {A, C}，得到 **CR=1.0、CR_pw=0.5**；未加载权重，也未运行 WebShop/TextWorld。
- 工程迁移建议：机器人评测可配对验证是否遗漏接触、限位或阻碍，但需要真实物理证据和闭环验证。这里的 Real 是原始软件基准，不是真机。

## 局限与风险

- 单个日志动作的似然差不代表完整动作分布。多条合理路径并存时，它不能保证选择排序一致；参考智能体的选择也会影响增益。
- GRPO 各配置只训练一次，没有跨训练种子的方差估计。表 2 的单步 EM 是 4 个设置里 3 个持平或改善，不能推为普遍改善。
- v2 附录 B.1/表 9 记载代表性训练为 8 张 A100 80 GB，仓库 README 写 4 张。两者不一致，不应拿其中一个当作复现硬件门槛。仓库明确不含 GRPO 循环、训练奖励集成与训练数据预处理；独立 Metric 3 不等于可复训。

## 关联页面

- [生成式世界模型：评测与虚实校准](../methods/generative-world-models.md)
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md) — 将原环境执行与动作回放配对的思路用于验收设计，并保留独立的真机成功判据。
- [WorldTruth：检验操作失败能否被保留](./paper-worldtruth.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 区分世界模型交互（WM）与原环境成对回放（W2R）的评测口径。
- [Agentic Robotics 纵深路线：公平归因评测](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [arXiv v2 正文与附录归档](../../sources/papers/behr-text-world-models.md)
- [作者源码与模型入口归档](../../sources/repos/behr-wm.md)

## 推荐继续阅读

- [Word2World 原文：Real、WM、W2R 协议](https://arxiv.org/abs/2512.18832)
