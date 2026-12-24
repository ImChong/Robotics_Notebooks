---
type: entity
title_en: "ConfluxNav: Unifying RL Specialists via On-Policy Distillation for Generalist Embodied Navigation"
project_id: confluxnav
project: https://luoac.github.io/ConfluxNav-web/
arxiv: "2612.34907"
status: complete
updated: 2026-12-24
tags: [paper, navigation, vla, reinforcement-learning, knowledge-distillation]
summary: "各导航任务独立在线 RL 后用学生自采轨迹进行多教师 on-policy 蒸馏，统一到共享离散轨迹 token 接口。"
original:
  - ../../sources/papers/confluxnav_arxiv_2612_34907.md
sources:
  - ../../sources/papers/confluxnav_arxiv_2612_34907.md
  - ../../sources/repos/lightnav-0-5.md
  - ../../sources/models/lightnav-0-5.md
related:
  - ./lightnav-0-5.md
  - ./lightnav-0-5-flash.md
  - ./paper-lightnav-0.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/zero-shot-object-navigation.md
  - ../methods/robot-navigation-workflow.md
---

# ConfluxNav：多导航强化专家的在策略蒸馏（On-Policy Distillation）

[论文](https://arxiv.org/abs/2612.34907) · [完整 HTML](https://arxiv.org/html/2612.34907v1) · [项目页](https://luoac.github.io/ConfluxNav-web/) · [官方所链 LightNav-0.5 代码](https://github.com/lightorigins/LightNav-0.5) · [4B 权重](https://huggingface.co/LightOriginsHQ/LightNav-0.5)

## 一句话定义

分别用 RL 学到三个导航任务的专长，再让同一学生在自己实际访问的状态上接受冻结专家的 token 级监督，合并为通用导航策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SFT | Supervised Fine-Tuning | 示范监督微调 |
| RL | Reinforcement Learning | 强化学习 |
| GRPO | Group Relative Policy Optimization | 组内相对优势策略优化 |
| MOPD | Multi-Teacher On-Policy Distillation | 多教师在策略蒸馏 |
| RVQ | Residual Vector Quantization | 分层残差量化 |
| KL | Kullback–Leibler Divergence | 分布差异 |
| EVT | Embodied Visual Tracking | 具身视觉追踪 |
| SR | Success Rate | 成功率 |
| SPL | Success weighted by Path Length | 按路径长度加权成功率 |

## 为什么重要

指令导航重路径忠实，物体目标导航重搜索与停止，追踪需要持续保持目标和距离。联合优化共享参数可能相互干扰。作者在同一 SFT 初始化下观察这一现象；但只与未单独联合调参的多任务 RL baseline 比较，不证明任何其他多任务 RL 都必然失败。

项目页明确将论文定位为 [LightNav-0.5](./lightnav-0-5.md) 的后训练技术报告。这里保留独立论文节点用于引用方法与实验；发布版的代码、权重及接口仍使用原产品节点，不创建第二套虚构仓库。

## 核心原理

### 输入输出

| 项 | 论文 §III |
|---|---|
| 输入 | 自然语言指令和单相机 RGB 历史，近帧多、远帧稀疏且池化。单目或全景；策略没有读取深度或里程计。 |
| 前缀 | affordance 图像平面点与可见目标点，各 x/y 两个 token、每轴 100 档；目标不可见时改用 novis。不是三维物体位置。 |
| 动作 | coarse + 两级残差 RVQ，三层各 256 码字，共同重构 10×3 SE(2) 相邻增量并积分为本体坐标系航点。 |
| 采样 | 间隔 0.1s、约 1s 预测范围；仿真 VLN/ObjectNav 每次执行三航点，EVT 一航点。时间步不是推理频率。 |
| 发布实现差异 | 公开 NavAgent 可收到每回合相机/本体配置；动作解码利用速度上限先验（取决码本），指向格式和轴刻度依 checkpoint 配置。目前公开配置为 100 档，每任务 64 历史帧额度，RVQ 三层各256项、特征30维，停机组合 [69,178,56]；两任务使用各自码本。论文的定长七 token 表述不能当作公开接口的字面字符串结构。 |

### 两段后训练

```mermaid
flowchart LR
  S["共享 SFT"] --> V["指令跟随 RL 专家"]
  S --> O["ObjectNav RL 专家"]
  S --> T["EVT RL 专家"]
  S --> U["同规模或小规模学生 SFT"]
  U --> E["学生自身闭环轨迹"]
  E --> R["按数据源选择单一冻结教师"]
  V --> R
  O --> R
  T --> R
  R --> K["采样 token 的裁剪反向 KL"]
  K --> U
```

- 专家：每次采样 48 个实例，每组八回合，丢弃全成功组，最多保留 32 组。VLN/ObjectNav 失败奖励按程度排序且设置标准差下限 0.1；追踪按目标可视、角度、距离及 oracle 航点质量评分。事件选样保留 ≤32 决策，只有一次 on-policy 梯度更新。
- 蒸馏：每次 128 个实例、每实例一回合，不丢弃失败。学生自己的动作使它看到自己会犯错的状态，而非只拟合教师完美轨迹。教师只对其任务源的 token 给概率，训练不再需要任务奖励。
- 令 δ = 学生 logp − 教师 logp；每采样 token 最小化阈值 c=3 的 Huber 形式，即小偏差 0.5δ²、大偏差线性，梯度等价于以 −clip(δ,−3,3) 为优势。训练不直接反传状态分布，也非教师多分布平均。

## 对比：同任务多教师蒸馏与多任务 RL

参数平均在 4B 上仅为 71.6%（表 VI），因为参数空间平均不直接约束学生在实际访问状态的行为；独立专家后用在策略蒸馏比同数据规模的各规模多任务 RL 基线均值更高。小模型 2B 的 DT 仍较直接多任务 RL 低 1pp，因此不是逐项必胜。

## 评测与结论

表 VI 三项全景 R2R/MP3D/DT 的等权 SR：

| 规模 | SFT | 多任务 RL | MOPD |
|---|---:|---:|---:|
| 4B | 63.3 | 74.2 | 75.8 |
| 2B | 60.4 | 72.9 | 74.0 |
| 0.8B | 57.7 | 66.3 | 69.4 |

三名 4B 专家各自只在自己的代表任务计分，合计均值 76.0%，不是一套可共同部署的策略。4B 学生 75.8%，较多任务 RL +1.6pp。全景下十项中八项 SR 超过作者所列此前方法，传感器和训练数据存在差异。0.8B 学生在 OVON unseen 为 46.9%，较对应专家58.9%低12pp；泛化能力损失并不均匀。Flash 发布视频的八项等权 65.60% 和纸面三项 69.4% 不可混比。

表 VII：ObjectNav 保留全成功组 MP3D SR 67.1→61.5；二值奖励使 OVON unseen 58.9→54.6。全决策训练一步 22.2 分钟，事件筛选 16.8 分钟。附录报告 SFT 16 个 H100 训练 22h，RL 与 MOPD 使用 8 GPU 节点。

## 工程实践：准确区分计划与部署

- 项目页 R2R 10 回合、单 RTX PRO 5000 Blackwell、batch1 从 RGB 到解析动作：4B 全景平均 153ms，0.8B 全景 71ms。
- 真机 4B Go2 的平均 269.6ms 是 80 帧从图像预处理到计划返回的端到端时延，包含 Jetson 7.6ms、等待 30ms、通信 64.6ms 和 RTX4090 服务端处理；相机异步 15Hz。不能推定为 Jetson 本地 4B 推理。
- 论文采用里程计将拍摄时刻的轨迹重新表达于此刻本体坐标系，再由 NMPC 跟踪。里程计用于控制器，不是论文学习策略视觉输入。
- 两个平台指令跟随 Go2 5/5、G1 4/5（手臂碰墙），物体导航均 5/5，另有五次 30s 追踪均未丢目标。试验范围有限。

## 源码运行时序图

本论文项目页链接已有 LightNav-0.5 推理服务。下图对应已读的公开 NavAgent 与 WebSocket 源码，非训练代码。

```mermaid
sequenceDiagram
  participant R as Robot client
  participant W as WebSocket Connection
  participant A as NavAgent
  participant E as Inference engine
  R->>W: login, reset
  R->>W: next RGB + instruction
  W->>A: observe frame
  A->>E: build sample, generate
  E-->>A: predicted text and RVQ codes
  A->>A: decode waypoint chunk
  A-->>W: Prediction
  W-->>R: waypoints, dt, stop
```

## 局限与风险

- 单训练种子、联合 RL 未专门调参；三组任务的奖励不同不意味着分工唯一最优。
- 代码与权重发布不等于训练数据/专家/2B/0.8B 均可下载。4B 公开权重单文件约 9.10 GB BF16，不能据此承诺 8 GiB GPU 可运行。
- 本次未复现训练、GPU 推理、仿真或真机；仅原文、官方页面、代码与模型元数据核验。
- 真机碰撞例说明平面策略没有自动覆盖人形摆臂几何；实际部署需独立安全和停止验证。

## 关联页面

- [LightNav-0.5 公开发布](./lightnav-0-5.md) · [Flash 0.8B](./lightnav-0-5-flash.md) · [LightNav-0 前代](./paper-lightnav-0.md)
- [视觉语言导航](../tasks/vision-language-navigation.md) · [零样本目标导航](../tasks/zero-shot-object-navigation.md) · [机器人导航工程流程](../methods/robot-navigation-workflow.md)

## 参考来源

- [论文原文归档](../../sources/papers/confluxnav_arxiv_2612_34907.md)
- [LightNav-0.5 源码](../../sources/repos/lightnav-0-5.md) · [公开模型配置](../../sources/models/lightnav-0-5.md)

## 推荐继续阅读

- [论文 §III–IV 及附录](https://arxiv.org/html/2612.34907v1)：动作编码、单次策略更新、多教师路由以及反向 KL。
- [项目页结果和部署](https://luoac.github.io/ConfluxNav-web/)：比较训练阶段及模型大小。
