---
type: entity
tags: [paper, neoteai, fudan, vtla, tactile, latent-tokens, offline-rl, flow-matching, contact-rich, vla]
status: complete
updated: 2026-12-11
arxiv: "2607.23782"
venue: "Technical Report"
code: "https://github.com/neoteai/N0-VTLA"
related:
  - ./neoteai.md
  - ./paper-n0-foundation.md
  - ./paper-n0-twam.md
  - ../methods/vla.md
  - ../concepts/visuo-tactile-fusion.md
  - ../concepts/contact-rich-manipulation.md
  - ./paper-taco-tactile-wm-vla-posttrain.md
  - ./paper-vt-wam-visuotactile-contact-rich.md
  - ../concepts/safe-real-world-rl-fine-tuning.md
original:
  - ../../sources/papers/primary-audit-arxiv-2607.23782v1.md
sources:
  - ../../sources/papers/primary-audit-arxiv-2607.23782v1.md
  - ../../sources/papers/n0_vtla.md
  - ../../sources/sites/research-neoteai-com.md
  - ../../sources/repos/n0-vtla.md
summary: "𝒩₀-VTLA（2026-07-25，NeoteAI×复旦 TEAI）：预测未来动作块的潜空间触觉 token 条件 flow-matching 动作专家；ALTER 离线 advantage；NeoReal 九任务均 47.2%（π₀.₅ 29.4%）。已有后训练工具、推理服务和基础权重。"
---

# 𝒩₀-VTLA（Latent Tactile Tokens · Vision-Tactile-Language-Action）

**𝒩₀-VTLA**（*Scaling Vision-Tactile-Language-Action Model with Latent Tactile Tokens*，[项目页](https://research.neoteai.com/n0-vtla/)，[技术报告 PDF](https://arxiv.org/pdf/2607.23782v1)）是 [NeoteAI](./neoteai.md) × 复旦 TEAI 在 [𝒩₀-Foundation](./paper-n0-foundation.md) / NeoData 上预训练的 **VTLA**：不把触觉当额外相机，而是 **预测下一动作块将造成的触觉变化 latent**，再条件 flow-matching 动作专家；部署语料侧用 **ALTER** 做 advantage 条件离线 RL。

| 机构 | 新智具身智能（NeoteAI）；复旦 TEAI |
|------|-----------------------------------|
| 日期 | 2026-07-25 |
| 开源 | [后训练与推理源码](https://github.com/neoteai/N0-VTLA/tree/5146e06499099fb14fcc44afdf037b6eeeeaeb89)、[基础权重](https://huggingface.co/NeoteAI/n0-vtla-base)；权重遵循 Gemma 条款 |

## 一句话定义

**让动作专家消费的是「即将发生的接触估计」，而不是「已经发生的触觉图像」。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视觉–触觉–语言–动作基础策略 |
| ALTER | Advantage Labeling from Trajectory Events and Relative Progress | 部署语料 → 阶段相对 advantage |
| FM | Flow Matching | 动作块去噪目标 |
| HIL | Human-in-the-Loop | 人机纠正轨迹进入 ALTER |
| NeoReal | NeoReal | 真机接触评测套件 |
| UniVTAC | UniVTAC | 仿真/接触评测套件之一 |
| VLA | Vision-Language-Action | 视觉–语言–动作基线族 |

## 为什么重要

- **纠正「触觉当相机」反模式**：接触信息稀疏、短窗；预测净变化 latent 比拼原始触觉帧更贴合 [视触觉融合](../concepts/visuo-tactile-fusion.md) 的阶段切换直觉。
- **离线可继续涨点**：ALTER 把失败、掉落、HIL 纠正变成阶段内 advantage，无需再交互——与 [TACO](./paper-taco-tactile-wm-vla-posttrain.md) 的「失败→纠错数据」叙事可对照。
- **同底座对照 WAM**：[𝒩₀-TWAM](./paper-n0-twam.md) 走联合未来生成；VTLA 走 **预测接触 token → 动作**，延迟与工程复杂度不同。

## 流程总览

```mermaid
flowchart TB
  subgraph enc [接触编码]
    B[episode 起始零接触基线]
    D[当前触觉 − 基线]
    E[冻结触觉视觉编码器 + 投影]
  end
  subgraph pred [预测]
    P[轻量 predictor]
    Z[未来触觉 latent z]
  end
  subgraph act [动作]
    VL[VL 骨干上下文]
    AE[flow-matching 动作专家]
    A[动作块]
  end
  B --> D --> E --> P
  VL --> P --> Z --> AE --> A
```

## 核心原理

### Predictive Touch

1. 每指：当前触觉相对 **开爪零接触基线** 差分 → 压制凝胶静态外观与安装偏置。  
2. Predictor 在 VL 上下文中估计 horizon 末相对当前的触觉变化，经 **对比匹配 + L1 空间重建** 锚定。  
3. \(z\) **prepend** 到 noisy action suffix；**当前接触 token 不直接**进 VL 前缀或动作专家。

### 三阶段训练

| 阶段 | 做法 |
|------|------|
| 1 Predictor | 只接地未来触觉目标 |
| 2 Action alignment | 掩码 VL 注意力，迫使专家依赖 \(z\) |
| 3 End-to-end | 恢复 VL 注意力；触觉编码器骨干保持冻结 |

### ALTER

- 语料：清洁示教 + 自主 rollout + HIL 纠正 + 分段恢复。  
- 触觉接触变化 + 运动/夹爪/视觉事件 → 候选边界；阶段内排序，**top 30% → Advantage: positive**。  
- 部署恒用 positive 条件做离线 flow-matching 改进。

## 源码运行时序图

按 [固定提交](https://github.com/neoteai/N0-VTLA/tree/5146e06499099fb14fcc44afdf037b6eeeeaeb89) 静态核对 `scripts/serve_policy.py`、`n0vtla/serving/websocket_policy_server.py` 与 `n0vtla/models_pytorch/n0vtla_policy.py`。默认动作块 50 步；部署说明建议按训练所用的重规划节奏执行。

```mermaid
sequenceDiagram
    participant C as 机器人侧客户端
    participant S as WebSocket 推理服务
    participant P as N0 VTLA 预测器与动作专家
    S->>P: 加载策略配置与检查点
    C->>S: 发送规范化接口的观察字段
    S->>P: infer 后调用 sample_actions
    P->>P: 编码视觉语言前缀并缓存
    P->>P: 从当前触觉预测潜变量并注入动作专家
    loop 流匹配积分
        P->>P: 复用前缀缓存，更新动作块
    end
    P-->>S: 返回动作块
    S-->>C: 返回动作和推理计时
```

## 工程实践

| 项 | 要点 |
|----|------|
| **数据** | 依赖 NeoData / [OpenNeoData](./paper-n0-foundation.md)；每 episode 前 ≥0.5 s 开爪零接触 |
| **动作空间** | 固定宽度容器；chunk 相对首姿态；单臂/双臂/手持共用 |
| **部署学习** | 保留失败与纠正轨迹；用触觉事件助分段，勿只留成功 demo |
| **与 TWAM 选型** | 要较低延迟、强 VLA 生态 → VTLA；要显式未来视触预演 → TWAM |

## 实验与评测

| 套件 | 𝒩₀-VTLA | 对照 |
|------|---------|------|
| NeoReal 九任务均成功率 | **47.2%** | π₀.₅ **29.4%** |
| NeoReal 均 progressive | **56.8** | 42.3 |
| UniVTAC + NeoSim 均 | **63.8%** | 最强基线 **44.0%** |
| UniVTAC | **83.1%** | InternVLA-A1 67.1% |
| NeoSim | **50.8%** | π₀.₅ 45.8% |
| ALTER：毛巾 / 装袋 / 纸箱 | **95 / 80 / 75%** | π₀.₅+ALTER 90 / 75 / 60% |

## 结论

**𝒩₀-VTLA 把触觉从「多一路观测」改成「动作生成内部的未来接触估计」，并用 ALTER 让固定部署语料继续涨点；报告给出对照，公开源码与权重可作为后续复现入口。**

1. **方法真影响**：预测 latent 接触 + 三阶段迫使动作专家消费它。  
2. **ALTER 是次主轴**：同 ALTER 下仍领先 π₀.₅，说明预训练触觉底座有留存优势。  
3. **Board Insertion 等从 0→25%** 显示接触歧义任务收益最大。  
4. **不要把当前触觉直接拼进 VL 前缀**——与作者设计相反。  
5. **复现边界**：已公开源码与基础权重；首先确认训练配置、观察键、触觉槽位与掩码，对齐部署环境。
6. **和 TACO 对照**：ALTER 偏 advantage 条件；TACO 偏生成纠错片段——可组合而非互斥。

## 与其他工作对比

| 工作 | 关系 |
|------|------|
| **[TACO](./paper-taco-tactile-wm-vla-posttrain.md)** | 同为「部署失败→再学习」；TACO 偏生成纠错片段，ALTER 偏 advantage 条件 |
| **OmniVTLA 等 tactile VLA** | 多把当前触觉当输入；𝒩₀-VTLA 强调 **预测未来接触 latent** |
| **[𝒩₀-TWAM](./paper-n0-twam.md)** | 同公司 WAM 路线；VTLA 更贴 VLA 生态与离线 RL |

## 局限与风险

- 官方发布提供基础权重、后训练与推理，不代表报告所有训练数据和任务检查点均可下载；本次未运行模型。
- 依赖视触觉硬件与零接触基线协议。  
- Offline RL 对分段与事件检测质量敏感；错误边界会污染 advantage。  
- 与 OmniVTLA 等名称相近工作勿混淆（不同机构/配方）。

## 关联页面

- [动作分块](../methods/action-chunking.md) — 延伸阅读，生成或执行动作序列。
- [NeoteAI](./neoteai.md) · [𝒩₀-Foundation](./paper-n0-foundation.md) · [𝒩₀-TWAM](./paper-n0-twam.md)
- [VLA](../methods/vla.md) · [TACO](./paper-taco-tactile-wm-vla-posttrain.md)
- [视触觉融合](../concepts/visuo-tactile-fusion.md)

## 参考来源

- [固定版论文全文核对](../../sources/papers/primary-audit-arxiv-2607.23782v1.md)

- [sources/papers/n0_vtla.md](../../sources/papers/n0_vtla.md)
- [sources/sites/research-neoteai-com.md](../../sources/sites/research-neoteai-com.md)
- [sources/repos/n0-vtla.md](../../sources/repos/n0-vtla.md)

## 推荐继续阅读

- [项目页](https://research.neoteai.com/n0-vtla/)
- [技术报告 PDF](https://arxiv.org/pdf/2607.23782v1)
- [𝒩₀-TWAM（同栈 WAM）](./paper-n0-twam.md)
