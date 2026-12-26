---
type: entity
project_id: oneflow-action-generation
tags: [paper, vla, wam, action-chunking, latency, inference-acceleration, training-free, tsinghua]
status: complete
updated: 2026-12-25
arxiv: "2612.37079"
project: https://ky-ji.github.io/oneflow/
code: https://github.com/ky-ji/OneFlow
original: ../../sources/papers/oneflow_arxiv_2612_37079.md
sources:
  - ../../sources/papers/oneflow_arxiv_2612_37079.md
related:
  - ../methods/action-chunking.md
  - ../methods/ai-model-serving-inference.md
  - ./paper-realtimewam-training-free-wam-acceleration.md
  - ./embodiedrt.md
summary: "OneFlow 将免训练 flow 策略的串行去噪摊销到连续重规划；warm 阶段一次 batched forward，OneFlow+ 配合 GPU 引擎，A100 五模型相对未优化多步 Native 10.3–30.3×。"
---

# OneFlow：跨重规划并行化 Flow 动作生成

原文：[arXiv v1 PDF](https://arxiv.org/pdf/2612.37079v1) · [项目页](https://ky-ji.github.io/oneflow/) · [官方代码](https://github.com/ky-ji/OneFlow)

## 一句话定义

不改变已有 flow policy 权重，把原本同一次请求内的 N 步 Euler 去噪分散到多个重规划时刻，并把 N 个不同噪声层同时组成 batch；仅 warm 条件下一次模型前向，不是只做一次去噪的蒸馏模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| NFE | Number of Function Evaluations | 网络前向次数 |
| VLA | Vision-Language-Action | 以视觉和语言为条件生成动作的模型 |
| WAM | World Action Model | 结合世界模型与动作生成的模型 |
| H / E / N | Prediction Horizon / Executed Steps / Denoising Steps | 预测块长度、已执行步数和去噪层数 |

## 为什么重要

对高动态操作，相机反馈有效期可能短于串行生成延迟；利用相邻预测窗口的重叠可保持多步求解质量，又让最新观测更快进入计划。

## 核心机制

- 冷启动保存 N+1 个完整动作块，每块单一噪声层，随后执行 clean chunk 的 E 步。
- 移窗 H-E 步并保留原噪声配对；尾部用阶段末动作减去对应源噪声后的残差加上相同的新噪声。
- 当前观测下 batched velocity 得到端点估计 D_i=C_i+r_i V_i，重建递推权重 α_i=r_(i+1)/r_i，可预计算下三角矩阵并一次乘法更新中间块。末层直接给输出。
- OneFlow+ CUDA Graph、共享条件与不变量、内核融合和自动调优。固定形状带来便利但增加显存或移植约束。

```mermaid
flowchart LR
  A["冷启动 N 次串行"] --> B["保留 N+1 层状态"]
  B --> C["滑窗及尾部噪声"]
  O["最新观测"] --> D["N 层批处理速度预测"]
  C --> D --> E["AffineScan 重建"]
  E --> B
  E --> F["执行 E 步"]
  F --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 控制调用方
  participant S as OneFlowSampler
  participant V as velocity_fn
  participant R as AffineScan
  U->>S: step(cond, noise)
  alt cold
    loop N 次
      S->>V: sequential Euler
      V-->>S: velocity
    end
  else warm
    S->>S: align_trajectory
    S->>V: flatten stage=batch
    V-->>S: batched velocity
    S->>R: update_trajectory
    R-->>S: 更新历史
  end
  S-->>U: clean action chunk
  U->>U: 执行前 E 步
```

## 动作生成与多步 Native 的评测对比

|模型/任务|多步 Native|OneFlow|OneFlow+|
|---|---:|---:|---:|
|RoboMimic state|53.2%|61.3%|61.1%|
|RoboMimic RGB|61.2%|64.7%|65.1%|
|XR0 SimplerEnv|74.0%|81.3%|79.2%|
|GR00T SimplerEnv|59.9%|62.5%|62.1%|
|Fast-WAM RoboTwin|89.4%|91.0%|91.1%|
|OpenWAM RoboTwin|82.1%|88.3%|87.5%|

A100 warm CPU-to-CPU action generation latency OneFlow+ GR00T 9.77ms、Fast-WAM 16.62ms；与已优化 Native 对比仅 1.4–3.5×。Franka 四任务分别微调100演示，50回合/方法；RTX4090模型推理46.99→11.97ms；冰球返回率6→66%、滚瓶18→72%、六碗堆叠0→30%、跟车可见时长12→54%。非同口径指标不能简单平均。

## 结论

OneFlow 利用相邻动作窗的重叠，在保留现有策略权重的条件下降低热态动作生成时延。

- 使用 `H > E` 的动作窗，每个回合重置采样器并检查批内状态隔离。
- 分别计量冷启动、热态与混合请求。以同一 GPU 和推理引擎上的多步 Native 为对照。
- 在真机上同时记录动作块生成时延和任务表现，按各任务的指标定义报告结果。

## 工程实践与局限

包 oneflow-policy，固定上游模型版本，Fast/OpenWAM A100 accepted profiles 要求 SM80/CUDA 等精确环境；其他 GPU 用 portable。先检查 reset 与状态隔离，混合 cold/warm batch NFE=N+1。部署需要 H>E，不能把 NFE=1 当作冷启动、全模型 FLOPs 或全链路控制频率；现有 WAM 只验证当前帧条件，不是未来视频生成加速。非商用许可证；作者数据未独立复现。

## 关联页面

- [动作分块](../methods/action-chunking.md)：重规划与执行窗的机制。
- [模型推理与服务](../methods/ai-model-serving-inference.md)：区分算子、模型和端到端时延。
- [RealtimeWAM](./paper-realtimewam-training-free-wam-acceleration.md)：不同的缓存与流水线优化。
- [EmbodiedRT](./embodiedrt.md)：部署运行时与动作队列、数值对拍。

## 参考来源

- [完整论文及源码核读](../../sources/papers/oneflow_arxiv_2612_37079.md)

## 推荐继续阅读

- [模型接入与精确环境](https://github.com/ky-ji/OneFlow/blob/main/docs/models.md)
- [执行引擎](https://github.com/ky-ji/OneFlow/blob/main/docs/execution-engine.md)
