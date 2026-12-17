---
type: entity
project_id: yuheng-progress-model
tags: [paper, robotics, progress-model, reward-model, in-context-learning, manipulation]
status: complete
updated: 2026-12-17
arxiv: "2611.38542"
project: https://primotion-ai.github.io/yuheng.github.io/
code: https://github.com/primotion-ai/Yuheng
institutions: [casia]
related:
  - ./paper-robometer.md
  - ./paper-prm4rl-progress-reward.md
  - ./cn-os-rynnvalue.md
  - ../methods/reinforcement-learning.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/yuheng_arxiv_2611_38542.md
sources:
  - ../../sources/papers/yuheng_arxiv_2611_38542.md
  - ../../sources/repos/primotion-yuheng.md
summary: "玉衡（Yuheng）由一条示范的参考关键帧和用户指定的进度锚点定义量尺，给任意查询画面评分，允许停滞和倒退；公开 4B 与 27B 推理实现和权重。"
---

# 玉衡：用上下文学习和语义对齐做通用进度建模（Yuheng: Toward Universal Progress Modeling through In-Context Learning and Semantic Alignment）

## 一句话定义

Primotion 联合西北工业大学、RWTH Aachen、中国科学院自动化研究所和深圳理工大学提出此方法：把一条成功示范的关键帧标成可调的进度量尺，再只看查询画面估计任务到了哪一步，而不是按视频播放到第几秒打分。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
| --- | --- | --- |
| ICL | In-Context Learning | 运行时提供参考，不因新任务更新参数 |
| VLM | Vision-Language Model | 编码指令、参考及查询画面 |
| OOD | Out of Distribution | 论文中的未见任务评测 |
| MAE | Mean Absolute Error | 预测进度和标注之间的平均绝对误差 |

## 为什么重要

同一个阶段可以耗时不同；掉落物体后，进度反而要下降。让示范明确“做到哪一步算多少”，可把视频片段筛选和策略反馈与钟表时间分开，也避免把任意截断视频的最后一帧当作成功。

## 核心原理

每个查询输入任务指令、单条示范的有序参考关键帧、进度锚点和当前视觉观测。VLM 隐状态提供锚点与查询表示，共享评分头根据表示及两者相互作用给各锚点打分；softmax 加权得到连续进度。语义训练目标在相邻锚值之间做软分配；监督基于明确的里程碑，而不是等距视频索引。标注可停滞或下降；参考锚值非递减并不强制查询轨迹单调。

```mermaid
flowchart LR
  A[指令和一条参考示范] --> B[选关键帧并标进度锚点]
  B --> C[与单张查询图组合]
  Q[当前查询图] --> C
  C --> D[视觉语言编码]
  D --> E[锚点匹配分布]
  E --> F[对进度锚点加权]
  F --> G[同一量尺的连续进度]
```

## 实验与评测

作者在 Yuheng Bench 上报告 90 个未见操作任务、1,101 条轨迹及 31,088 帧。其中 442 条成功、110 条不完美、549 条失败（论文以人工终点进度的三段阈值划分），另有截断前缀子集专门测试虚报完成。训练单独使用 16,321 条审核轨迹；不是一个任务只用一条轨迹训练，也不是数据总量和对照按同协议对齐。

| 模型 | 综合分 | 帧级 MAE |
| --- | ---: | ---: |
| Yuheng-27B | 75.7% | 9.8 个百分点 |
| Yuheng-4B | 73.3% | 11.3 个百分点 |
| GPT-6-Astra | 75.5% | 12.0 个百分点 |
| GRM 2.0 8B | 64.9% | 21.9 个百分点 |

## 对比

表 1 的综合分汇总进度排序和终局判别等协议；不同对照各用其原生支持的参考或文字接口。相对 GPT-6-Astra 的 0.2 个百分点仅是该协议的点估计。与 [Robometer](./paper-robometer.md) 相比，关键差别是推理时显式输入用户定义的视觉进度锚点；[RynnValue](./cn-os-rynnvalue.md) 预测的是剩余时间，不应直接比帧级进度误差。

## 工程实践

- [官方模型卡与文件](https://huggingface.co/primotion-ai/Yuheng/tree/main) 标明：4B 为单个 FP32 safetensors（下载约 17.76 GB），27B 为 22 个 FP32 分片及索引（约 104.35 GB）；作者预估转 FP16 后仅权重分别为 8.27 和 48.59 GiB，未含激活及运行开销。

- 用“同一成功标准、不同执行速度”的多条序列和失败前缀做验证。分开看排序、标定误差、误判成功、倒退检测。
- 先用文件夹离线评分确认锚点覆盖关键步骤再考虑在线使用。别把进度模型当独立安全停机信号；校验条件和控制器应独立。
- 4B 官方 B200 示例的峰值分配是 8.92 GiB（FP16，查询 batch 2）；8GB 显卡不应默认能直接加载。文件下载体积、常驻显存与端到端控制延迟是三件事。

## 源码运行时序图

固定 [官方提交 9c761aa](https://github.com/primotion-ai/Yuheng/tree/9c761aadfa2f3f67b4be1358971063280e7eca58)。示例入口 `example_inference.py`；未下载权重或运行。

```mermaid
sequenceDiagram
  participant CLI as example_inference.py
  participant API as Yuheng.predict_progress
  participant Prep as prompt.prepare_batch
  participant PM as ProgressModel.forward
  CLI->>API: 复用已加载模型，传入锚图及逐帧查询
  API->>API: 校验锚值区间并归一化
  API->>Prep: 逐查询构造多模态输入及标记位置
  Prep-->>API: 返回锚点与查询的位置和张量
  API->>PM: CUDA 推理
  PM-->>API: 返回锚值加权结果
  API-->>CLI: 回映原区间，各查询独立返回
  CLI->>CLI: 写成功与失败示例的逐帧 JSON
```

## 局限与风险

- 最后一张参考图可以只是片段末尾；该锚值不自动等于整任务成功。单帧也未必能区分看起来相同、历史不同的状态。
- 跨本体示例是用参考去评分不同本体的视频，不是把控制策略零样本部署到另一台机器人。论文下游 RL、筛选与运行监控是用法讨论，没有给出因采用 Yuheng 带来的统一闭环成功率增益。
- 公开的是推理代码与权重；未核实全部训练数据及重训管线可下载。源文件的模型资产许可不必然覆盖其他产物。

## 结论

Yuheng 最实用的点是让进度的含义可由一条已标注的示范指定，再检查停滞、倒退和不同本体上的同一里程碑。是否适合作为强化学习奖励或运行时停止信号，还得单独验证。

## 关联页面

- [Robometer](./paper-robometer.md) · [PRM4RL](./paper-prm4rl-progress-reward.md) · [RynnValue](./cn-os-rynnvalue.md)
- [强化学习](../methods/reinforcement-learning.md) · [VLA](../methods/vla.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [论文 v1 通读核对](../../sources/papers/yuheng_arxiv_2611_38542.md)
- [官方推理实现核对](../../sources/repos/primotion-yuheng.md)

## 推荐继续阅读

- [项目主页](https://primotion-ai.github.io/yuheng.github.io/) · [官方 Playground](https://primotion-ai.github.io/yuheng.github.io/playground.html)：可加载内置示例，也可选择同一任务的参考视频和待评估视频（界面标注各最长 3 分钟）。给参考视频的 2–11 个关键帧指定进度值；页面说明每 0.5 秒评估一帧。试用输出是进度曲线，不会执行机器人动作。
- [论文 v1](https://arxiv.org/abs/2611.38542v1) · [官方权重](https://huggingface.co/primotion-ai/Yuheng)
