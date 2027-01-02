---
type: entity
tags: [paper, model-based, diffusion, koopman, mpc]
status: complete
updated: 2027-01-02
arxiv: "2609.28920"
related:
  - ../overview/embodied-research-12-papers-recover-wam-technology-map.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-177.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-177.md
  - ../../sources/papers/bkmbd_koopman_diffusion_arxiv_2609_28920.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md
summary: "BK-MBD（2609.28920）：Koopman 升维 + 双线性动力学批量推演扩散规划候选，面向实时控制。"
authors:
  - "Bohyeong Pak"
  - "Kangmin Lee"
  - "Sanghyun Kim"
institutions: [kyung-hee]
---

# BK-MBD

**Koopman-Accelerated Model-Based Diffusion for Real-Time Robot Control**（[arXiv:2609.28920](https://arxiv.org/abs/2609.28920)，[项目页](https://rcilab.khu.ac.kr/bkmbd/)）收录自 [具身智能小站 12 篇盘点（恢复/WAM 专题）](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)。

> 署名核对（2027-01-02）：[arXiv:2609.28920v1 作者元数据](https://arxiv.org/abs/2609.28920v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.28920v1) 中明确匹配的已注册机构：Kyung Hee University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**每控制步一次状态升维，在 Koopman 空间用双线性模型加速 model-based diffusion 采样规划。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SR | Success Rate | 任务成功率 |
| WAM | World Action Model | 联合预测未来观测与动作 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略 |
| RL | Reinforcement Learning | 强化学习 |

## 为什么重要

- 纳入 [12 篇技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md) 与同期失败恢复、异步 WAM、接触感知、持续学习、安全 RL 条目横向对照。
- 步骤 2.5 开源结论：**待发布**。

## 流程总览

```mermaid
flowchart TD
    subgraph OFFLINE["离线辨识（§III-B）"]
        DATA["交互数据 D：记录的轨迹"] --> FIT["在长度 T 的轨迹片段上拟合：解码特征预测误差 + 潜状态贴近编码器像的项（stop-gradient）"]
        FIT --> MODEL["双线性 Koopman 模型：Ψθ、A、B0、Bi、解码器 C（Bi 初始化为 0）"]
    end
    MODEL --> LIFT
    subgraph STEP["在线：每个控制步（Algorithm 1）"]
        ST["当前状态 s_t → 任务特征 b(s_t)"] --> LIFT["编码器只提升一次：z = Ψθ(τ(b))"]
        LIFT --> DRAW["第 j 阶段：围绕热启动的 U 抽 N 个候选 Uk = U + σj·εk，投影到控制约束集"]
        DRAW --> ROLL["批量双线性 rollout：z⁺ = M(u)z + B0·u，解码 b̂ = C·z，累加代价 Jk"]
        ROLL --> W["softmax 权重 wk（温度 α）→ 代价加权均值 U ← Σ wk·Uk"]
        W --> NEXT{"还有下一阶段（σ 递减，共 S 阶段）？"}
        NEXT -->|是| DRAW
        NEXT -->|否| OUT["执行 u0，序列平移一步作下一周期热启动"]
    end
```

图依据：论文 §III-B（辨识）、Algorithm 1 与 Fig.1（每个控制步）

## 核心信息

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.28920](https://arxiv.org/abs/2609.28920) |
| **项目页** | https://rcilab.khu.ac.kr/bkmbd/ |
| **代码** | — |
| **开源** | **待发布** |

## 实验与评测（公众号口径）

- 指标与数字以 [公众号盘点](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md) 与 **原文 PDF** 为准；读复现前核对仿真/真机与 attempt 定义。


## 源码运行时序图

**不适用**（无统一官方入口或未开源）。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [Diffusion Policy](../methods/diffusion-policy.md) | 从示范学去噪生成动作序列；BK-MBD 是 **model-based** diffusion，靠动力学模型推演候选做采样规划 |
| [MPPI](../methods/mppi.md) | 同为「采样轨迹 + 模型前向推演」的在线规划；BK-MBD 把推演放到 **Koopman 升维空间的双线性模型** 里以求实时 |
| [DWMP](./paper-dwmp.md) | 同用 Koopman 线性化，但 DWMP 把 Koopman 本体 WM 作为 **策略表征**；BK-MBD 用于 **规划期批量推演** |
| [Streaming-WAM](./paper-streaming-wam.md) | 同期都针对 **实时性** 瓶颈；Streaming-WAM 让 WAM 推理与运动 **异步重叠**，BK-MBD 是 **加速单步规划本身** |

## 结论

**总判：BK-MBD 适合作为「每控制步一次状态升维，在 Koopman 空间用双线性模型加速 model-based diffusion 采样规划。…」方向的入口页；机制细节以 arXiv 与项目页为准。**

1. 与 [12 篇技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md) 对照，避免与其它 arXiv 混淆。
2. 开源为 **待发布** 时从项目页/GitHub 再核实一次再写复现计划。
3. 涉及异步 WAM 或恢复评测时，同时记录 **正常起点 SR** 与 **偏差后恢复率**（若适用）。

## 工程实践

比较采样规划时间时锁定候选数、阶段和控制周期。

## 局限与风险

模拟 drone 与物理操纵臂是不同验证，不推广到其他具体载具。

### 原文核对：证据与适用边界

表 I 两平台的仿真控制周期均设 50 ms；表 II 的 oracle 行采用真实动力学模型滚动。

模拟 drone 与物理操纵臂是不同验证，不推广到其他具体载具。

## 关联页面

- [具身研究 12 篇（恢复/WAM）技术地图](../overview/embodied-research-12-papers-recover-wam-technology-map.md)
- [Manipulation](../tasks/manipulation.md)

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-177.md)

- [论文归档](../../sources/papers/bkmbd_koopman_diffusion_arxiv_2609_28920.md)
- [公众号 12 篇清单](../../sources/blogs/wechat_embodied_station_12_papers_recover_wam_2026-09-27.md)
- [arXiv PDF](https://arxiv.org/pdf/2609.28920)：已通读方法部分（实验与附录以略读为准）：§II 预备知识（MBD 更新与线性/双线性提升）、§III 双线性 Koopman MBD（A 至 C 前半）、Algorithm 1

## 推荐继续阅读

- [arXiv:2609.28920](https://arxiv.org/abs/2609.28920)
- [项目页](https://rcilab.khu.ac.kr/bkmbd/)
