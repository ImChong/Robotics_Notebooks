---
type: entity
project_id: sagevla-a2
arxiv: "2612.06090"
status: complete
updated: 2026-12-07
tags: [paper, vla, manipulation, shlab]
project: https://sage-physicalai.github.io/sagevla-a2/
code: https://github.com/Sage-PhysicalAI/SageVLA-A-series
code_scope: "SageVLA-A-series 主分支的 SageVLA-A2 模块与 deploy/infer_sagevla_a2.py"
project_distinction: "不同于共享仓库的 InternVLA-A1.5：A2 同一自回归主干联合文本、图像、离散动作监督并使用独立模型和部署入口。"
summary: "SageVLA-A2 用一个自回归视觉语言主干联合建模视觉历史、文本推理、未来图像和离散动作，并用轻量 flow-matching 专家生成连续动作。"
original:
  - ../../sources/papers/sagevla-a2-arxiv-2612-06090.md
sources:
  - ../../sources/papers/sagevla-a2-arxiv-2612-06090.md
  - ../../sources/sites/sagevla-a2.md
  - ../../sources/repos/sagevla-a2.md
related:
  - ../methods/vla.md
  - ../tasks/loco-manipulation.md
---

# SageVLA-A2：基于统一自回归推理的零样本指令跟随 | SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning

## 一句话定义
SageVLA-A2 用一个自回归视觉语言主干联合建模视觉历史、文本推理、未来图像和离散动作，并用轻量 flow-matching 专家生成连续动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 由视觉条件与指令生成动作 |
| FDM | Forward Dynamics Model | 先动作、再预测其视觉后果 |
| IDM | Inverse Dynamics Model | 先想象未来、再生成相应动作 |
| SFT | Supervised Fine-Tuning | 专项操作或新本体的监督微调 |

## 为什么重要

短动作块只监督控制结果。SageVLA-A2 从预训练阶段就加入帧历史与结构化文本，并复用轨迹中的未来帧；同一个模型可以按部署预算跳过文字或未来画面。

| 项目 | 信息 |
|---|---|
| 机构 | 上海人工智能实验室 Physical Intelligence Team |
| 论文 | arXiv:2612.06090v1，2026-12-03 |

## 核心机制

Qwen3.5-4B 主干与 825M 连续动作专家共享全注意力 K/V 状态。任务、状态和当前／历史图像为前缀；文本字段分别写最近已完成事项、场景、当前子任务。训练时通过模式标记混合「未来图像→动作」的逆动力学顺序与「动作→未来图像」的正动力学顺序；统一 next-token 目标按文本、IBQ 图像、FAST 动作分别使用合法词表。低延迟执行从缓存前缀连续解码，未来图像无需每次渲染。

```mermaid
flowchart LR
  H["图像历史、状态与指令"] --> V["统一自回归视觉语言主干"]
  V --> T["进度、场景和子任务"]
  T --> I["训练：先未来图像再动作"]
  T --> F["训练：先动作再未来图像"]
  I --> R["共享可用的条件特征"]
  F --> R
  V --> R
  R --> P["连续动作块与闭环执行"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant D as deploy infer_sagevla_a2
  participant R as ACone ROS2 or Lift2 ROS1
  participant H as 历史采样及预处理
  participant P as SageVLAA2Policy
  participant E as 连续动作专家
  D->>R: get_observation
  R-->>D: 当前图像与机器人状态
  D->>H: 缓存头部画面并组装输入
  D->>P: 生成前缀或可选文本与未来图像
  P->>E: 条件缓存生成动作块
  E-->>D: 连续动作
  D->>R: 还原动作顺序与尺度后执行 step
```

静态核对 `deploy/infer_sagevla_a2.py` 的 `build_model_input`、`predict_chunk`、动作反变换及机器人调用；未在本地运行模型或真机。

## 工程实践

- 用与检查点匹配的相机、动作表示、张量填充键和 ROS 驱动；ARX ACONE 与 Lift-2 分别走 ROS2 和 ROS1。
- 推理先对比 text、none 与 text_image 模式，分开记录模型动作块时间、机器人控制循环时间和任务成功。
- 公开源码有实机和开环入口；README 将部分基准脚本和专项微调脚本标成待发布，不凭已发布权重推断训练全链路齐全。

## 评测与对比

- 作者使用约 18,000 小时机器人演示及 300 万多模态问答。真机零样本指在预训练中已见过的平台 ARX-ACONE / ARX-LIFT2 上，无目标任务 SFT；不是新本体零样本。
- 图 9 的目标抓取成功率为 85.7%，关闭文本推理为 47.6%；三明治的 70.0% 对 10.0% 是平均步骤进度；倒液关闭文字由 82.2% 升至 91.1%。
- X2Real ID 的移动操作成功率 76.67%、DAG 进度 87.67%；WET-OP Bench 六个留出任务成功率 2.5%、阶段进度 22.8%。两者均为基准成绩。
- 单 RTX 5090 文本推理约 764.5 ms/动作块，跳过文本约 128.6 ms/动作块，不是末端实时控制周期。

## 结论

历史与结构化推理在语义定位和多阶段操作中有收益，但并非每个动作块都需要先生成文字。

- 把无任务专项数据与无本体数据严格分开展示。
- 拿成功率和步骤进度做不同的验收指标。
- 用任务事件与延迟测量选择是否启用文字推理。

## 局限与风险

Wuji 灵巧操作及跟随参考视频属于微调后的专门场景，不能并入预训练本体零样本结论。未来可变时域和更自适应的推理切换尚未作为当前功能验证。

## 关联页面
- [SageVLA-D0](./paper-sagevla-d0.md)：独立的双系统接触操作研究，用异步腕力反馈修正机械臂轨迹。

- [视觉语言动作模型](../methods/vla.md)
- [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [论文原文归档](../../sources/papers/sagevla-a2-arxiv-2612-06090.md)
- [作者项目归档](../../sources/sites/sagevla-a2.md)
- [源码归档](../../sources/repos/sagevla-a2.md)

## 推荐继续阅读

- [官方模型集合](https://huggingface.co/collections/InternRobotics/sagevla-a2)：比较基础版与基准专项检查点。
