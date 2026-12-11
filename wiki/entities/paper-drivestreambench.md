---
type: entity
project_id: drivestreambench
tags: [amap, autonomous-driving, benchmark, video, vlm]
status: complete
updated: 2026-12-10
arxiv: "2611.40972"
code: "https://github.com/AMAP-ML/DriveStreamBench"
summary: "DriveStreamBench 评测视觉语言模型能否在只看到当前及过去驾驶视频的条件下，按用户要求及时告警，并在事件未发生时保持静默。"
original: ../../sources/papers/drivestreambench_arxiv_2611_40972.md
sources:
  - ../../sources/papers/drivestreambench_arxiv_2611_40972.md
---

# DriveStreamBench：流式驾驶视频中的用户条件监测与告警 / Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video

## 一句话定义

DriveStreamBench 不只问模型是否看懂路况，还测它是否能在持续观看前视视频时记住用户的监测条件、选对首次告警时刻，并在目标事件未发生时保持静默。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 接受前视图像与自然语言条件 |
| NSR | Negative Silence Rate | 负会话全程静默的比例 |
| VRU | Vulnerable Road User | 如行人或骑行者 |
| OOD | Out of Distribution | 本文同时更换告警语义与视频来源的独立压力测试 |
| SFT | Supervised Fine-Tuning | DriveStream-SFT 使用基准训练集监督微调 |

## 为什么重要

问答可以等用户开口才回答；主动告警则必须同时做到有事及时打断、没事不打扰。任何时刻都不说话会在负例上得满分，却在正例上零命中。这也是不能用普通视觉问答准确率或平均响应延迟代替告警评测的原因。

## 核心原理

- **共用事件，逐层诊断。** L1 是单帧目标识别，L2 是自车相关的空间与交通关系，L3 是短时事件问答，L4 是持续监测与告警。L1/L2 报准确率，L3 报二分类 F1。L3-Gated AlertScore 要求正例的成对 L3 问题也答对才给 L4 命中分；它是辅助诊断，不证明告警在因果上依赖模型的推理过程。
- **固定时间协议。** 源片段 10 FPS，默认按 2 FPS 提供画面，每秒决策一次；不向模型提供未来帧或剩余时长。正例看第一次非静默输出：必须解析为 `ALERT` 且处于容许窗口；无告警或首次无效输出不算命中。负例任何告警或无效输出都会破坏静默。严格文本解析和流式迁移基线的动作适配分别记录。
- **按事件语义定义窗口。** 前车起步、刹车灯亮起、信号灯变化等要求参考时刻后告警；相邻车切入、行人或骑行者过路允许略提前。两类窗总宽均为 τ：前者为参考时刻到其后 τ，后者为参考时刻前后各 τ/2。AlertScore 是及时命中率 Hit@τ 与 NSR 的调和平均；主榜以五类 L4-Core 各自的 AlertScore@2s 做宏平均，S6 突然出现另报。
- **样本和划分。** 表 2 给出 L4-Core 5,003 个训练会话、1,949 个测试会话，另有 399 个 L4-OOD 会话；每个 L4 会话对应一个 L3 问题。Core 来自 nuPlan；训练与测试按片段划分且监测指令完整措辞不重叠，但可能共享行车日志、路线和地域。S6 来自外部行车记录仪片段，语义与视频域同时变化。

```mermaid
flowchart TD
  Source["候选事件与同类负例"] --> Labels["人工核验与参考时刻标注"]
  Labels --> QA["L1 识别、L2 关系、L3 事件问答"]
  Labels --> Watch["L4 用户条件和因果帧流"]
  Watch --> Decision["每秒输出告警或静默"]
  Decision --> Metric["首次有效时机与负例静默共同计分"]
  QA --> Gate["用成对 L3 核对 L4 正例命中"]
  Metric --> Gate
```

## 工程实践

固定版评测链路见 [官方代码归档](../../sources/repos/amap_drivestreambench_v1.md)。运行前先验证数据版本、图片路径和 10 FPS 标注索引；需要真实评测时，在具备相应许可的前提下单独取得 nuPlan 图像和外部视频。计时应区分视频时间与墙钟推理延迟，后者建议另报超期率与尾延迟。

```mermaid
sequenceDiagram
  participant CLI as run_l4
  participant Run as SessionRunner
  participant Frames as frame_sampler
  participant Model as 模型适配器
  participant Eval as evaluate.py
  CLI->>Run: 载入会话条件及可用帧
  Run->>Model: 重置会话状态
  loop 每个决策回合
    Run->>Frames: 取当前回合可见帧
    Frames-->>Run: 因果帧索引和视频时间
    Run->>Model: 当前帧、条件、历史与视频时间
    Model-->>Run: 原始回复
    Run->>Run: 追加回复、时间与推理延迟
  end
  Run-->>CLI: 返回完整会话轨迹
  CLI-->>Eval: 预测 JSONL 供离线评分
  Eval->>Eval: 解析首次非静默决策并按事件族聚合
```

### 源码运行时序图

官方仓库 `AMAP-ML/DriveStreamBench` 提供基准运行与评测脚本 `drivestreambench/inference/run_l4.py`、`drivestreambench/inference/run_l123.py` 与 `drivestreambench/inference/latency.py`（检出入口符号 `run_l4, run_l123, per_session_latencies`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as drivestreambench/inference/run_l4.py
    participant HARN as drivestreambench/inference/run_l123.py
    participant AGT as drivestreambench/inference/latency.py
    participant MET as drivestreambench
    RUN->>HARN: Load benchmark manifest and task suite via run_l4
    HARN->>AGT: Dispatch task observation and query run_l123
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video |
| 作者 | Yi Wang、Xin Zhao、Tian Meng、Rui Dai、Chi Zhang、Cui Tang、Bingzheng Liu、Fucheng Wang、Haopeng Zhang、Ruidong Ding、Yang Li、Kaikui Liu、Xiangxiang Chu |
| 机构 | 阿里巴巴集团高德地图（AMAP, Alibaba Group） |
| 版本 | 2026-11-30，arXiv:2611.40972v1；官方仓库标注 NeurIPS 2026 |
| 开放资源 | v1.0.0 评测和训练配方、标注、Croissant 元数据；不含原始视频与 SFT 权重 |

## 实验与评测

以下比较限于论文指定协议；流程通过不代表模型成绩已复现。

## 基线对比与消融

| 作者报告，L4-Core 表 3 | Core Macro AlertScore@2s | 解读 |
|---|---:|---|
| Qwen3-VL-8B / 32B 零样本 | 30.3% / 41.7% | 完整 Core 榜单上的开源权重对照 |
| DriveStream-SFT-L4 / DriveStream-SFT | 62.1% / 72.3% | 同为 Qwen3-VL-8B 起点；后者加入 L1–L3 多任务监督 |
| 人工校准参考 | 91.2% | 2 FPS 抽样子集，人工可连续按键，与模型 1 Hz 决策并非同协议排名 |

完整 SFT 的 Hit@2s 为 62.0%、NSR 为 96.5%；主榜 72.3% 是五类分数的宏平均，不是把这两个汇总值直接取调和平均。低资源切入类 S4 的完整 SFT 得分仅 31.0%。闭源 API 使用最长 15 秒的短版协议，不与完整榜单直接排名。

## 结论

这个基准最值得复用的是把「何时提醒」和「何时不提醒」分开验证，而不是把车载问答能力当作主动告警能力。

- 先固定用户条件、因果输入和决策频率，再比较模型或适配器。
- 把正例时机、负例静默、格式错误和墙钟延迟拆开汇报，以定位故障。
- 报告域内、稀有类别和域外结果；若要主张跨路线或跨地域泛化，另外做对应留出。
- 域内多任务微调相对 L4-only 提升 10.2 个百分点，并不支持实际道路部署结论。

## 局限与风险

只用前视视频和英语条件，核心划分并非日志或地域互斥；S6 不能单独归因于语义或视觉域变化。实验不评估驾驶决策、车辆控制、人机告警负荷或真实道路安全。官方发布的是评测实现和标注，不含原始视频和 SFT 权重。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [机器人视觉感知](../methods/robot-visual-perception.md)
- [Generalist Action Critic](paper-generalist-action-critic.md)：驾驶候选动作评价，区别于本论文的监测输出。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照具身与物理世界 VLM 的分层感知与流式评测口径。

## 参考来源

- [DriveStreamBench v1 论文核读](../../sources/papers/drivestreambench_arxiv_2611_40972.md)
- [作者代码、数据工具与固定发布归档](../../sources/repos/amap_drivestreambench_v1.md)

## 推荐继续阅读

- [arXiv HTML 全文](https://arxiv.org/html/2611.40972v1)
- [DriveStreamBench v1.0.0 发布页](https://github.com/AMAP-ML/DriveStreamBench/releases/tag/v1.0.0)
