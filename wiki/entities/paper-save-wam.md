---
type: entity
status: complete
updated: 2026-12-01
project_id: save-wam
arxiv: "2611.36361"
tags: [paper, wam, manipulation, action-chunking, tsinghua, striding-ai]
original:
  - ../../sources/papers/save_wam_arxiv_2611_36361.md
sources:
  - ../../sources/papers/save_wam_arxiv_2611_36361.md
related:
  - ../concepts/world-action-models.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ./paper-fast-wam.md
  - ./paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md
summary: "SAVE-WAM 把异步 WAM 输出当作草稿，用更新观测和一次流速度评估分段验收；发现偏移即丢弃未执行后缀并重规划，在保留推理重叠的同时恢复部分成功率。"
---

# SAVE-WAM：异步世界-动作模型的环境反馈式推测动作验证（Speculative Action Verification with Environment Feedback for Asynchronous World-Action Models）

## 一句话定义

为异步动作生成加一层免训练的段级反馈：用更新的观测决定继续执行预生成动作，还是弃掉未执行尾部并重规划。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World-Action Model | 将环境演化与动作纳入模型 |
| FDM | 论文未给出展开 | LingBot-VA 的未来观测预测式异步方案 |
| RTC | Real-Time Chunking | 让下一段生成以已承诺动作作条件 |
| AAC | Adaptive Action Chunking | 对比用的自适应动作块执行方案 |
| SR | Success Rate | 回合成功率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Ruiqi Xie、Tianchen Zhao、Yiran Shi、Feng Gao、Chao Yu、Qingmin Liao、Yu Wang |
| 机构 | 清华大学、跨步智能（Striding AI） |
| 版本 | arXiv:2611.36361v1，2026-11-26 |
| 开放状态 | 截至 2026-12-01，未在论文或官方材料中核实 SAVE-WAM 自身公开实现；底座或 RLinf 开放不等于该插件开放 |

## 为什么重要

异步预测在上一个块仍执行时就计算下一个块，省去停顿，但抓空、物体移位等变化会让尚未执行的草稿失效。SAVE-WAM 区分生成长块和承诺执行短段，使新观测来得及纠正尚未执行的动作。

## 核心原理

1. **提议与提交分开。** 用 FDM 或 RTC 等原异步机制生成长动作草稿，拆为较短的验证段。已提交段继续执行；未执行后缀仍可丢弃。
2. **一步速度校验。** 用固定噪声水平将候选段映射到流的中间位置；以更新观测条件做一次速度场前向，计算预测速度和由草稿定义的目标速度之差。实现按动作分组加权，避免尺度大的坐标主导分数。论文的动作误差界有光滑性等前提，该分数不是碰撞或硬件安全保证。
3. **流水化验证。** 当前已提交段执行时采集更新观测，用已提交段和待验段拼成两段窗口保持时间对齐。仅按待验段残差决定验收；拒绝时从更新状态提前启动重规划，未执行的尾部不再进入控制队列。

```mermaid
flowchart TD
  a["异步底座用较早观测生成长块草稿"] --> b["拆为短验证段"]
  b --> c["执行已提交段并采集更新观测"]
  c --> d["拼接已提交段与下一待验段，做一次速度场前向"]
  d --> e{"待验段残差是否过阈"}
  e -->|"未过阈"| f["提交下一段"]
  f --> c
  e -->|"过阈"| g["丢弃未执行后缀，启动重规划"]
  g --> b
```

## 实验与结果

| 范围 | 作者报告 | 口径 |
|---|---|---|
| RoboTwin 2.0，LingBot-VA，50 项 clean / randomized | FDM Async-64 82.76% / 83.20%，加入验证后 92.76% / 89.20%；clean Sync-16 为 92.80% | 每项各 50 回合；clean 平均有效段 31.55 vs 同步 16，即约 1.97×，不是 1.97× 实测加速 |
| 同一 clean 对照 | 76.66 s → 91.43 s（无验证异步→有验证）；同步为 97.97 s | 只有成功回合计完成时间；73.8% 是推理时间被异步执行掩蔽的比例 |
| LIBERO-10，LingBot-VA | Async-16 69.40%，加入验证 95.80%，Sync-8 96.00% | 该公开底座检查点只覆盖 LIBERO-10，不能写成全 LIBERO |
| 单臂 Franka 真机，两项各配置 10 次 | Cube-to-Plate 与 Dynamic Pick 分别 9/10 和 7/10，与 Sync-16 持平；成功回合 44.1→28.5 s 和 50.6→33.4 s（1.55×、1.51×） | Async-32 无验证为 4/10 和 1/10；高频率与加长草稿同时使用，提速不是验证器本身降低了模型每次推理的耗时 |

## 结论

该方法把“是否继续用旧模型输出”变成可测的闭环决策，适合做执行层对照而非把成功率直接归结为更强的模型。

- 固定底座、观察和动作接口，单独改变异步调度、草稿长度与验证。
- 共同报告成功率、有效动作块、推理重叠比例和端到端时间。
- 对抓空或目标位移等扰动记录拒绝、重规划和恢复，不只评测顺利样本。
- 区分模型残差阈值与机器人自身的安全监控、停机条件。

## 源码运行时序图

**不适用。** 未核实可运行的官方 SAVE-WAM 源码，上图为论文方法。

## 工程实践

在 [动作块](../methods/action-chunking.md) 调度器中显式标注观测时戳、草稿起止步、已提交边界和当前关节状态。先在 [操作任务](../tasks/manipulation.md) 的回放中验证时序偏移与中断处理，再看阈值的迁移成本；论文超参不宜直接作为新控制器的默认值。

## 与其他工作对比

FDM 用生成时预测到的未来观测减轻偏差，RTC 约束下一块与已承诺动作接续；SAVE-WAM 在草稿出来后继续读取真实反馈。此外它选择执行长度，但与只依据旧观测或预定规则的 AAC 不同，拒绝会触发重规划。

## 局限与风险

- 有验证的异步不是所有设置下最快；成功率改善伴随额外验证和重规划开销。
- 分数依赖流式底座与动作尺度，不能自动推广到任意策略；水平、任务和通信时延改变后需复查阈值。
- 真机仅单臂、两项小样本任务；成功回合计时不含失败重试工时。

## 关联页面

- [世界-动作模型](../concepts/world-action-models.md)
- [FastWAM](./paper-fast-wam.md) 与 [LingBot-VA](./paper-sa-2601-21998-lingbot-va-causal-video-action-world-model-for-g.md)
- [WAM 纵深 Stage 4](../../roadmap/depth-wam.md)：部署中的执行与修正分工。

## 参考来源

- [SAVE-WAM v1 来源归档](../../sources/papers/save_wam_arxiv_2611_36361.md)

## 推荐继续阅读

- [RTC 原论文](https://arxiv.org/abs/2506.07339)：已有异步执行机制可作为同底座的对照。
