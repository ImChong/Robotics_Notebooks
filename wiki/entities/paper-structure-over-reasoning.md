---
type: entity
project_id: structure-over-reasoning
tags:
  - paper
  - embodied-agent
  - navigation
status: complete
updated: 2026-12-09
arxiv: "2610.25130"
project: https://anonymous.4open.science/r/structure-over-reasoning-PAGE
related:
  - ../concepts/llm-robotics-control-interfaces.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-01-56-papers-technology-map.md
original:
  - ../../sources/papers/structure_over_reasoning_arxiv_2610_25130.md
sources:
  - ../../sources/papers/structure_over_reasoning_arxiv_2610_25130.md
  - ../../sources/sites/structure-over-reasoning.md
  - ../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md
summary: "Structure over Reasoning（arXiv:2610.25130）：把小VLM的方向判断累积到语义地图，再用图搜索和停止门控决定行动；统一预算仿真对照支持结构化设计，最强粗粒度基线差异的区间仍包含零。"
---

# Structure over Reasoning: Unified Zero-Shot Navigation with a Small Vision-Language Model · 结构优先：用小型视觉语言模型统一零样本导航

Zeqi Li、Xunyi Zhao、Zerui Li、Sihao Lin、Qi Wu 和 ShiJie Li（慕尼黑工业大学、Adelaide University、A*STAR I2R），[arXiv v1](https://arxiv.org/abs/2610.25130v1)，2026-10-18。原有盘点页保留为发现线索，正文改按论文核对。

## 一句话定义

**把小VLM的方向判断累积到语义地图，再用图搜索和停止门控决定行动；统一预算仿真对照支持结构化设计，最强粗粒度基线差异的区间仍包含零。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 输出局部语义证据的视觉语言模型 |
| VLN | Vision-Language Navigation | 视觉语言导航 |
| SR | Success Rate | 停在目标 3 米内的回合比例 |
| OSR | Oracle Success Rate | 路径曾进入目标半径，不要求在那里结束 |
| SPL | Success weighted by Path Length | 同时衡量成功和路径效率 |
| CoT | Chain of Thought | 在路线提案和部分重跑基线中使用 |

## 为什么重要

能在某张图里认出目标，不代表能判断该走多远、从哪走或什么时候停。论文把高频的局部语义判断留给 Qwen3-VL-4B，将全局路径和停止交给显式地图与轨迹证据，分别评估「经过目标」和「在目标附近停止」。

## 流程总览

```mermaid
flowchart TD
    A["每步输入: 12 视角 RGB + 深度全景, 位姿, 语言指令"] --> B["深度 → 距离扫描 → 占据栅格 (鸟瞰地图)<br/>可达自由空间 St 与测地距离"]
    B --> C["自由空间提取骨架图<br/>节点为走廊/房间中心, 边界节点为 frontier"]
    A --> D["Qwen3-VL-4B 问题一: 逐视角打 0-4 分<br/>该方向看起来像目标吗"]
    D --> E["路线无关语义场 (belief field)<br/>中心化得分投影到 30° 楔形, 对数域回火更新 + 小均匀泄漏"]
    C --> F{"指令含路线子句?<br/>(精细粒度 kr > 0)"}
    F -- "是" --> G["门控路线查询 (CoT): 给出 frontier 列表<br/>模型选出路线所指的 frontier 作为提案"]
    G --> H["测地核重加权场, 按 λ̃ 收缩耦合<br/>(提案只重分配场内质量)"]
    F -- "否 (粗粒度)" --> I["门关闭, 仅语义场驱动"]
    E --> H
    E --> I
    H --> J["动作效用: 场质量 + 提案牵引 + 探索奖励<br/>− 行程代价 − 折返惩罚"]
    I --> J
    J --> K["在基准航点预测器给出的候选中取 argmax 并移动"]
    A --> L["Qwen3-VL-4B 问题二: 最佳视角 + 指令 + 轨迹<br/>此处是否应停止 (一词回答)"]
    L --> M{"终止器阶段一: 轨迹门<br/>当前轨迹得分不低于历史最佳 − δ?"}
    M -- "接受" --> N["停止, 结束 episode"]
    M -- "拒绝" --> K
    K --> O{"终止器阶段二: 剩余预算 T−t > 回到最佳位置所需步数 + 1?"}
    O -- "是" --> A
    O -- "否" --> P["回走到轨迹得分最佳位置并结束"]
```

图依据：论文 §III Method (A-D) / Fig.1 / 式(1)-(9)

## 核心机制

- 语义场只用目标短语，逐视角 0–4 分投影至可见的 30° 扇区；不同于校准后验，重复观察的证据权重随回访衰减。
- 只有含路线子句时才用 frontier 提案，且只重分配已有场质量；候选航点仍由基准工具提供，模型不直接控制位移。
- 停止票要通过当前与历史轨迹分数的比较。剩余步数不足时返回最佳曾访点；仿真里的可返回性保证依赖 Tel-Hop 位移假设，真机沿轨迹回走，不能直接套用证明。

## 源码运行时序图

论文只指向[匿名预告入口](https://anonymous.4open.science/r/structure-over-reasoning-PAGE)。本次无法核实可执行代码、逐回合日志或真机视频的公开状态，因此上图为方法流程，不作为源码运行时序。

## 实验与评测

| 口径 | 论文 v1 的结果 |
|---|---|
| 仿真细粒度，30 步（表 I） | SR **36.20%** 对最强重跑基线 **27.13%**；配对差约 +9.1 个百分点，95% 区间 [+3.1, +15.2]。 |
| 仿真粗粒度，30 步（表 I） | SR **51.61%** 对最强重跑基线 **45.39%**；按共同回合进行配对，约 +6.5 个百分点，95% 区间 [−0.2, +12.9]，包含零。该方法也并非粗粒度 SPL 或 nDTW 最优。 |
| 细粒度停止消融，40 步（表 II） | 完整 42.11%；去除停止机制 20.97%，但 77.42% 的路径曾进入目标 3 m。不能把 40 步消融与 30 步主表混排；30 步时移除预算返程也未观测到下降。 |
| Unitree Go2 真机（表 VII） | 细／粗各 25 回合，结果 9/25 与 11/25；同设备最强对照 6/25 与 8/25。每档仅相差 3 次成功，是可行性证据而非稳健优势。推理由外部双 RTX 3090 服务器执行。 |

主对照使用 Isaac Sim 内的 VLNVerse 子集（细 188、粗 192，实际配对排除少数加载失败回合）。使用 Tel-Hop：位移跳到候选终点，不覆盖 Strict 的碰撞计分；不与公开榜单的不同步数、运行行为或训练策略直接排名。

## 与其他工作的对比

- **对比统一预算重跑基线（表 I）：** 在 30 步细粒度设定下 SR 36.20% 优于最强重跑基线 27.13%（配对差约 +9.1 个百分点，95% CI [+3.1, +15.2]）；但在粗粒度设定下 SR 51.61% 对 45.39% 的配对差 95% CI 为 [−0.2, +12.9]（包含零），且并非粗粒度 SPL 或 nDTW 最优。
- **对比扩大 VLM 职责的变体：** 论文测试的 13 种加大模型职责变体均未带来可靠收益，且目前路线候选距离排序接近随机，尚无配对随机 frontier 对照以单独归因路线理解收益。

## 工程实践

把到达、正确停下、路径代价、求解时延与碰撞率分开记录；从仿真迁到实体时，将返回预算由位移步数换成自由空间内的实际可行轨迹及执行时间。论文在 RTX 5090 上汇报的是模型调用（缓存条件下约 1.51 秒），不是包含转动 RGB-D 相机和行走的端到端延迟。

## 局限与结论

路线候选的距离排序接近随机；没有配对的随机 frontier 对照，不能把细粒度的收益专归因于更好的路线理解。13 种加大模型职责的变体均未见可靠收益，但运行方差较大，若干设置也在评测子集上探索过。结果支持在本设置下把语义证据与停止控制分开，不证明结构化方法对所有模型、连续运动协议或未知场景更强。

## 关联页面

- [llm-robotics-control-interfaces](../concepts/llm-robotics-control-interfaces.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：固定步数、位移协议和停止标准再比较。
- [embodied-station-2026-11-01-56-papers-technology-map](../overview/embodied-station-2026-11-01-56-papers-technology-map.md)

## 参考来源

- [structure_over_reasoning_arxiv_2610_25130.md](../../sources/papers/structure_over_reasoning_arxiv_2610_25130.md)
- [wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md](../../sources/blogs/wechat_embodied_station_56_papers_libero_dynamic_latency_eval_2026-11-01.md)
- [arXiv:2610.25130](https://arxiv.org/abs/2610.25130)
- [arXiv v1 全文](https://arxiv.org/html/2610.25130v1) · [PDF](https://arxiv.org/pdf/2610.25130v1)：正文 §§I–V、图 1 与表 I–VII。

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.25130)
- [项目页](https://anonymous.4open.science/r/structure-over-reasoning-PAGE)
