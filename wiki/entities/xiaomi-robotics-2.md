---
type: entity
project_id: xiaomi-robotics-2
project: https://robotics.xiaomi.com/xiaomi-robotics-2.html
code: https://github.com/XiaomiRobotics/Xiaomi-Robotics-2
tags: [vla, foundation-policy, cross-embodiment, manipulation, flow-matching, xiaomi, xiaomi-robotics]
status: complete
updated: 2026-12-30
original:
  - ../../sources/sites/xiaomi-robotics-2.md
  - ../../sources/repos/xiaomi-robotics-2.md
sources:
  - ../../sources/sites/xiaomi-robotics-2.md
  - ../../sources/repos/xiaomi-robotics-2.md
related:
  - ./xiaomi-robotics-1.md
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ./robocasa.md
summary: "XR-2 统一多本体及人类操作轨迹，对因果视觉动作上下文做结构化文本和连续流匹配双监督，异步历史预填；官方 48 项真机评测 52/96，双机 20 小时折叠 3294 料箱，模型尚未发布。"
---

# Xiaomi-Robotics-2：面向真实世界的通用机器人基座模型

## 一句话定义

小米 2026-12-30 发布的通用 VLA，重点是多来源动作语义对齐、长时序闭环纠错以及低成本新任务适配；以异步历史 KV 预填维持动作生成实时性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 从视觉、语言与状态到动作 |
| VLM | Vision-Language Model | 视觉语言骨干 |
| UMI | Universal Manipulation Interface | 无本体操作采集 |
| DiT | Diffusion Transformer | 连续动作生成头 |
| KV | Key-Value | 注意力键值缓存 |
| SR | Success Rate | 任务成功率 |

## 为什么重要

| 项目 | 内容 |
|---|---|
| 机构 | 小米机器人实验室（Xiaomi Robotics） |
| 首发 | 2026-12-30 官方技术博客 |
| 定位 | 通用移动与双臂操作策略；现实场景连续可靠工作 |
| 公开现状 | 仅博客与仓库 README/LICENSE，技术报告、模型和 API 待发布 |

相比 [XR-1](./xiaomi-robotics-1.md) 更强调真实部署的时间上下文、任务纠错而非只展示静态成功率。跨本体训练的数据不一定共享原始关节动作；先对齐空间坐标和动作语义才能复用，不能把未见环境的开箱成绩理解为任意硬件零样本。

## 核心原理

1. **数据对齐与多样性。** 20 多种机器人配置加 Ego / UMI；统一动作空间、坐标系、夹爪表示；清除跟踪误差、静止轨迹、跳变与状态动作错位。细粒度 LLM 分段标注及语义/视频联合重采样降低重复性。
2. **训练双监督。** 任务指令、多视角图像历史与结构化动作文本在因果 VLM 序列中交织；VLM 以 next-token prediction 学动作语义，多个观测点共用 DiT，从当前本体状态加 VLM 上下文进行流匹配，形成连续动作块。
3. **推理避开逐 token 动作解码。** 当前图像、历史上下文、本体状态 → DiT 迭代生成动作，已执行动作转成统一结构化文本追加至历史，而不是等待 VLM 逐个产生动作 token；执行结果再参与下一次决策。
4. **异步 prefill。** 下轮历史观测和对应动作提前进入 KV cache；当前 chunk 播放期间完成，下一观测到达后只新增当前帧编码和动作解码。Figure 9 的 3 历史帧 + 当前帧与两帧滑移是示意；真实周期及硬件时延未公开。

## 流程总览

```mermaid
flowchart TD
  R["跨本体 Robot / Ego / UMI"]
  C["坐标动作对齐、清洗、分段标注与重采样"]
  V["因果 VLM：多帧图像、任务与动作文本"]
  D["共享 DiT：本体状态与上下文条件流匹配"]
  S["结构化动作文本监督"]
  R --> C --> V --> D
  V --> S
  H["已执行动作与观测历史"]
  K["执行当前块时提前 prefill KV"]
  N["最新观测与本体状态"]
  H --> K --> D
  N --> D
  D --> A["连续动作块与机器人执行"]
  A --> H
  A --> F["工况扰动与数字孪生补充数据"]
  F --> C
```

## 源码运行时序图

**不适用**：官方仓库仅发布 README、LICENSE，未见可运行入口。上述流程图来自官方 Figure 5–9，不代表已查验的软件调用链。

## 实验与评测

| 范围 | 官方结果 | 条件与边界 |
|---|---|---|
| 开箱展示 | 成功完成 200+ 开放任务 | 同一权重，无额外微调；七项典型未见环境和物体，训练未见 3D 打印机操作；不是 200 次全成功的随机抽样统计 |
| 48 项开放任务量化 | 52/96=54.2% SR；平均任务进度 78.1% | 每项两次；工具使用 5/18=27.8%，搬移 17/24=70.8%；逐条进度复核见归档 |
| 六项少样本微调 | 20% 数据 XR-2 48.92%、XR-1 17.28%、π0.5 13.89%；全量 70.71/43.06/45.06% | 小于 2 h / 10 h 为平均每任务示范量，不是训练墙钟时间；同量最强基线比为 2.83× |
| 汽车工厂 | 两台共 20 h、3294 箱 | 数字孪生训练补充多种偏移、摩擦与遮挡工况；连续挑战为官方陈述，未发布逐轨迹日志 |
| 家庭 | 超过 25 min 衣物处理与收纳 | XR-2 配合 LLM 任务规划，不是纯单 VLA 完成全局规划；未公开多次统计 |
| RoboCasa365 | 69.2% 对 XR-1 57.4% | 50 项仿真多任务评测，12-25 官网快照与访问时第三方榜一致；非 Agentic 第一，综合排名第三；Composite-Unseen 44.8%，低于 GPT-6.2-Astra 61.1% |
| HumanoidDojo / Loco-Mani Arena | 系列 30.8% / 47.9% | 官网展示为 Xiaomi-Robotics 系列快照，不能归因于 XR-2 的独立测试；后者榜单后来新增更高模型 |

## 工程实践

- **产线吞吐换算而非单机节拍。** 3294/20=164.7 箱/h（两机合计）；若两台都占用全 20 h，则 82.35 箱/台时、43.72 台秒/箱。缺少逐机、换料、失败与等待数据，不能据此定 OEE 或成功率。
- **历史预填的部署重点。** 区分观测年龄与预填/解码延迟；历史 KV 必须绑定同一观测、执行动作版本和下轮目标时间。新的观测到达，若预填尚未完成或状态被突发接管，应按明确缓存失效规则处理。这是复现建议，非已核实的 XR-2 实现。
- **源码状态：** [官方仓库](https://github.com/XiaomiRobotics/Xiaomi-Robotics-2) 当前 32755558 仅 README/Apache-2.0 LICENSE；未公开权重、训练及部署程序；报告和模型按钮为 Coming soon。HF 检索无 XR-2 模型。不可直接沿用 XR-1 的维度、DiT 配置或控制频率。

## 结论

XR-2 的工程信号是持续执行、失败纠正与数据适配同时被量化，但连续挑战不能替代完整可靠性统计，尚未具备独立复现条件。

1. 开放任务展示规模和预先定义测试集成功率分开看。
2. 两台机器人合计吞吐不是一台机器的固定周期；后续核对干预/故障/补料等日志。
3. 异步预填隐藏历史编码开销，不消除新观测编码和流匹配延时，重点测整链端到端尾时延。
4. 权重和代码开放后再确认动作接口、模型容量与训练/推理硬件。

## 与其他工作对比

| 方向 | XR-1 | XR-2 |
|---|---|---|
| 数据 | 10 万小时 UMI 预训练与跨本体对齐 | 20+ 机器人配置加 Ego/UMI，多源语义与视觉重采样 |
| 动作 | Choice Policies 与 DiT 连续生成 | 结构化动作文本监督与连续流匹配并行，执行动作回填历史 |
| 部署 | 已公开 5B 后训练和异步 Socket 推理 | 官网异步历史预填描述，暂无可运行入口 |
| RoboCasa365 | 57.4% | 69.2% |

## 局限与风险

- 未发布完整报告、模型权重、训练及部署源码或数据；未自行运行模型，不宣称已独立复现。
- 真机评测仅官方报告，200+ 成功展示无总尝试分母，48 项每项两次，工厂无逐机失效统计；家务演示组合 LLM。
- 未公开总训练量、参数量、动作尺寸、频率、GPU、精确异步缓存失效机制或延迟分位数。
- 仿真系统和首发快照与真机部署不能互作成功率证据；榜单未见复合任务仍有差距。

## 关联页面

- [Xiaomi-Robotics-1](./xiaomi-robotics-1.md)
- [VLA](../methods/vla.md)
- [Action Chunking](../methods/action-chunking.md)
- [Manipulation](../tasks/manipulation.md)
- [RoboCasa365](./robocasa.md)
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [官方技术博客原文归档](../../sources/sites/xiaomi-robotics-2.md)
- [官方仓库核查](../../sources/repos/xiaomi-robotics-2.md)
- [RoboCasa365 榜单](https://robocasa.ai/leaderboard.html)

## 推荐继续阅读

- [Xiaomi-Robotics-2 官方技术博客](https://robotics.xiaomi.com/xiaomi-robotics-2.html)
- [XR-1 论文](https://arxiv.org/abs/2607.15330) 与 [开源实现](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1)
