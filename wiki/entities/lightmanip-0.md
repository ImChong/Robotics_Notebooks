---
type: entity
project_id: lightmanip-0
project: https://www.lightorigins.com/blog/lightmanip-0
tags: [light-origins, foundation-model, vla, autoregressive, action-chunking, manipulation, real2sim2real, reinforcement-learning]
status: complete
updated: 2026-12-24
summary: "LightManip-0 统一具身规划与自回归离散动作流，Real2Sim2Real RL 改进仿真成功率；三双臂数字孪生宏平均43.8%。公开文档/API为每臂10D TCP块16×10/20、30Hz执行，需实名密钥；未公开模型权重。"
related:
  - ./light-origins.md
  - ./light-o1.md
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../concepts/embodied-scaling-laws.md
  - ../concepts/whole-body-control.md
  - ./robodojo.md
  - ./robotwin.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/sites/lightmanip-0.md
  - ../../sources/sites/lightmanip-0-api.md
original:
  - ../../sources/sites/lightmanip-0.md
  - ../../sources/sites/lightmanip-0-api.md
---

# LightManip-0：物理智能的沙漏形态 | The Shape of Physical Intelligence

## 一句话定义

亮源新创 2026 年 12 月 24 日发布的通用操作基础模型，将语言推理、空间锚定计划、视觉和离散动作放到同一自回归序列中，以低频计划约束高频执行，并用多源数据学习及 Real2Sim2Real 强化学习提高执行能力。开放的是需要授权密钥的早期 API 和调用文档，不是已开源权重。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 用视觉和语言条件预测动作 |
| UMI | Universal Manipulation Interface | 手持操作示范数据来源 |
| RL / SFT | Reinforcement Learning / Supervised Fine-Tuning | 仿真反馈优化与示范学习 |
| TCP | Tool Center Point | 此处定义为夹爪闭合的指尖前端 |
| EEF | End Effector | 手臂末端执行器 |
| WBC | Whole-Body Control | 人形需另接全身控制器跟踪双手 TCP |
| API | Application Programming Interface | 官方云推理调用接口 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 团队 | 亮源新创（Light Origins），Jiaming Zhou、Teli Ma、Qiming Zhang、Liang Pan 等；官网四位共同一作 |
| 原文 | [中文技术报告](https://www.lightorigins.com/blog/lightmanip-0) · [英文技术报告](https://www.lightorigins.com/en/blog/lightmanip-0)，2026-12-24 |
| 开发者 | [API 控制台](https://platform.lightorigins.cn/) · [模型概述](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/) · [输入输出协议](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/schema/) |
| 开源/复现边界 | 可核实 API 文档和示例代码；需要账户开通、实名、密钥、额度；无已核实公开模型权重、训练或服务端代码。 |
| 模型参数 | 报告未披露模型参数量、骨干、完整码本、单次推理预算及绝对训练量 |
| API I/O | 同步 RGB+每臂10D状态+指令；输出16行每臂10D TCP相对目标 @30 Hz，含 moving/stop |
| 真机 | 技术报告双臂、四足、人形定性演示；公开 API 当前单/双臂两指夹爪，不支持灵巧手及边走边操作，人形须另接 WBC |

## 为什么重要

显式计划给底层策略提供更强上下文，能在多条合理轨迹中选一类。例如同一拿杯子指令，可以握杯沿、上抓或侧抓，加入明确抓法可缩小动作分布；模型执行时仍需新视觉反馈动态调整。与只输出每步动作的纯反应式策略不同，该架构意在复用语义推理与长时上下文，同时不把 LLM 推理强加在每个控制周期。

## 流程总览

```mermaid
flowchart TD
  task["指令与同步多视角视觉 / 本体状态"] --> reasoning["低频 System 2：显式计划与 2D 锚点"]
  reasoning --> context["计划作为当前动作上下文"]
  task --> context
  context --> ar["统一自回归动作 token 预测"]
  ar --> decode["连续轨迹解码"]
  decode --> client["公开 API 返回 TCP 动作块"]
  client --> local["独立本地 IK / WBC 与安全控制"]
  local --> sensing["执行 / 同步视觉与状态"]
  sensing --> context
  sensing --> replan["子目标或物理约束变化"]
  replan --> reasoning
  data["Teleop、UMI、LightSim"] --> sft["统一交织序列训练 / SFT"]
  sft --> rl["Real2Sim2Real / LightRL 异步仿真采样"]
  rl --> ar
```

图依据官方报告图1–4、图7及开发文档；公开 API 的客户端行为与内部训练实现分层，低层控制并非模型直接给电机输出。

## 核心机制

### 1. 同一自回归流中的快慢系统

将直接策略 p(a|o,g) 分解为 p(z|o,g) × p(a|o,g,z)：z为带空间定位的具身计划、a为动作块、o为观测、g为指令。先形成 z，再交替读取新图像、输出离散动作块；当子目标或物理约束变化才更新计划，已有 z 保留在注意力上下文。动作分词器编码轨迹、解码为连续运动。模型内部动作 token 数量、控制快慢模态实际更新时间及架构细节未公开。

### 2. 多源数据、损失代理与成本

遥操作覆盖不同机械臂和人形，UMI 捕捉多样操作，LightSim 提供可扩展仿真；统一视频、二维物体点、具身计划、动作轨迹。图4 的实际网站 bundle 内有24条展示 episode（三来源各8），公开曲线是相对首帧 EEF 位移与开度的约5 Hz可视化采样，token stream 为观察/计划/动作摘要，不能当作训练完整码表或策略控制频率。图5 的33组展示 checkpoint 点计算 Pearson r 单臂 -0.962、双臂 -0.935，支持该评测范围内留出集 action loss 作为配比优化代理，未说明跨分布外推。固定 Token 预算 UMI/Teleop 为主，固定估计资金预算使仿真占比明显提升；不应把官网图形最优标记当精确配方。

### 3. LightRL：端到端仿真调度

CPU运行 LightSim 物理；LightRender 批量 ray tracing 与策略推理共置 GPU，图像直接写 CUDA tensor。单 worker 划分 microbatch，重叠推理与物理/渲染；多 worker 异步收集足够轨迹再更新，滞后轨迹延续旧策略进入下轮，CPU 预取后续场景。作者报告训练吞吐约 2.3× 初始基线。未公开绝对吞吐、硬件规模或处理异步旧策略数据的算法细节。

## 公开 API 的具体接口

API POST /v1/inference，选择 model=LightManip-0；开始前 GET /v1/manipulation/config 获取机器人与相机布局。同期输入和输出按 arm_order、views 固定排序。

| 变量 | 单臂 | 双臂 |
|---|---|---|
| arm_order | single | left、right |
| views | left；或 left、top | left、right；或 top、left、right |
| RGB | 每视图同一时刻一张640×480 JPEG/PNG | 同左，三路可选 |
| state | 10数 | 20数（左10+右10） |
| relative_actions | 16×10 | 16×20 |
| moving | 每臂1个布尔值 | 左、右各1个 |
| fps / chunk_size | 30 / 16 | 同左 |
| block_hz / image_lead | 15 / 4 | 同左 |

每臂索引（0起）：

| 字段 | 单臂或左臂 | 右臂 | state | relative_actions |
|---|---|---|---|---|
| 位置 | 0–2 | 10–12 | 各臂本地基座坐标系实测 xyz（m） | 当前块起点 TCP 坐标系的相对 xyz（m） |
| 姿态 | 3–8 | 13–18 | r11,r21,r31,r12,r22,r32（旋转矩阵前两列） | 相对起点姿态，同样6数 |
| 夹爪 | 9 | 19 | 实测闭合度，0 全开、1 全闭 | 绝对目标闭合度 |

图4 训练样本的 **openness** 与 API **closedness** 正好相反。API 动作的16行均相对**整个动作块起点**，不可把相邻行累加。单/双臂布局由 config 选择；少一路相机就不上传，不能以黑图或重复画面填补。

客户端30 Hz逐行执行16行约0.533s。采集时刻 early lead=4/15s=8/30s≈267ms，即执行第8行后发下一步，并继续执行第9–16行；下一响应晚到就停在最后目标。30 Hz 是目标执行频率，不是 API 请求频率或电机 PD 频率。无等待时每16行请求一次（名义约1.875次/s）；真实网络时延与客户端编解码另行测量。

## 源码运行时序图（已公开客户端，不是模型服务器）

```mermaid
sequenceDiagram
  autonumber
  participant R as Recorded / Robot adapter
  participant S as Session
  participant API as Cloud API
  participant B as run / background worker
  participant P as place / local controller
  S->>API: GET manipulation/config
  API-->>S: layouts, fps, lead
  B->>R: capture and measure
  B->>S: step with NEW_SESSION
  S->>API: POST inference (step=0, lead=0)
  API-->>S: Session ID, relative actions, moving/stop
  S-->>B: result
  B->>R: measure current TCP
  B->>P: place rows at chunk start
  P->>R: execute first part at 30Hz
  B->>R: capture fresh images and state
  B->>S: next step (same session)
  S->>API: POST inference, lead=4
  P->>R: execute remaining rows
  API-->>S: next actions or stop
  S-->>B: result or wait holding last target
  B->>R: hold when completing or error
  S->>API: DELETE session
```

依据官方[调用示例代码](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/example/)的 Session、run、place、Recorded 入口和真实接口文档。源码 AST 编译与 place() 的无网络合成 10/20维坐标换算通过；未验证授权 API 响应、真实执行或训练指标。官方仿真文档所指 Light-O1 examples/yam 在固定 main 948b90d 的167项树中缺失、raw 404，当前不能把指南宣称的 YAM MuJoCo demo 当作公开可运行代码。

## 评测结果（作者报告）

### 跨本体数字孪生

图10 三套双臂仿真、相同6任务，单个统一权重：

| 模型 | Flexiv Rizon 4s | I2RT YAM | X2Robot Desk | 宏均 |
|---|---:|---:|---:|---:|
| LightManip-0 | 54.0% | 44.8% | 32.6% | 43.8% |
| Ora | 7.3% | 47.5% | 5.0% | 19.9% |
| Dream-1 | 7.6% | 25.9% | 0.0% | 11.2% |
| Wall-X | 0.0% | 4.9% | 16.8% | 7.2% |

平均提升23.9pp；YAM 上 Ora 更高，故非每本体第一。视频2双臂、四足及人形同指令零样本真机片段是定性展示，无统一成功率。

### RoboDojo Open-8 与输入消融

ARX X5 公开基准：整体 SR28.5%/进度31.9，最佳基线 Ora10.5%；七个非通用抓取任务 SR22.0%/progress25.9，最强基线3.1%。图11任务结果 74/76/26/26/26/0/0/0%（通用抓取、对齐积木、计算、叠块、分类、传送带、工具收纳、倾倒）；后三项0，不能用平均值掩盖失败或把进度分当成功。报告没有逐任务分母或完整硬件评测日志。

RoboTwin 2.0 同 checkpoint，每条件700回合，7任务各100，将简短指令替换为具身计划，57.4→75.1%（+17.7pp）；叠三块 1→27%，微波炉 53→45% 退化。六项提升而非全部提升，固定权重条件实验不能证明独立在线计划器总能生成同质量计划。

### 强化学习的内部仿真验证

图8 RL训练同任务族指标：最优 SFT 各指标各自最佳 checkpoint 总体/单臂/双臂50.9/54.0/45.8%，RL 后67.1/71.7/59.4%。图9两策略都成功的配对试验，中位执行时间15.0→9.5s，抓空回合相对少47%；抓空后同一夹爪重试53→83%，成功复抓10.5→4.1s（仅有后续同夹爪抓成功的回合），最终成功35→70%。耗时为模拟时间、不含推理；真机更顺滑是定性报告。

## 工程实践与局限

- 公开接口需要账户已开通、实名、API key及额度；开发指南列新账户赠10000次额度（按计费用量记录消耗）。无密钥 config 返回401，未做计费调用，不能声称授权推理已跑通。
- moving=true 的手臂以实测 TCP 作块起点；false 沿上一次目标避免控制偏差逐段累积。stop 不是任务成功判据、可能不出现，客户端必须检查回合/任务上限、释放会话。首步及换指令时停住、image_lead=0。保护停、未收到动作或超时按文档结束并新建会话，不继续外推。
- 安全控制、IK、接触与碰撞/限位均是本地责任，API 不负责。先离线回放和仿真、无动作真机观测、低速监护测试，再验证正常速度和网络中断。需对独立的图像编码+往返+本地控制延迟进行 P95 实测。
- 公开 API 桌面单/双机械臂两指夹爪，不支持灵巧手或边走边操作；人形接入时，由另一 WBC 负责全身协调，API 提供左右手 TCP 目标，不是可直接接关节模组的全身力矩策略。
- 模型/训练实现和权重未核实公开；当前独立 GitHub/HF 组织均无 LightManip 模型，官方文档里的仿真依赖仓示例仍缺失，不等于完整开源。
- 现有报告的内部仿真、公开 benchmark、真机展示协议分开，无法用报告数字代替新场景平台的独立验收。

## 关联页面

- [亮源新创](./light-origins.md) 与 [Light-O1](./light-o1.md)：不同版本/能力与发布模式。
- [VLA](../methods/vla.md)：视觉语言动作策略的范式。
- [Action Chunking](../methods/action-chunking.md)：动作块执行、采样与等待截止线。
- [具身 Scaling Laws](../concepts/embodied-scaling-laws.md)：离线代理与闭环验证。
- [全身控制](../concepts/whole-body-control.md)：人形的外部双手目标协调。
- [RoboDojo](./robodojo.md)、[RoboTwin 2.0](./robotwin.md)：基准口径与场景。
- [操作任务](../tasks/manipulation.md)：夹爪/末端与闭环接触。
- [VLA 纵深路线](../../roadmap/depth-vla.md)：接口部署与数据规模策略。

## 推荐继续阅读

- [LightManip-0 官网报告](https://www.lightorigins.com/en/blog/lightmanip-0)
- [LightManip-0 API 输入输出协议](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/schema/)
- [机器人接入](https://platform-docs.lightorigins.cn/zh-cn/models/manipulation/robot/)

## 参考来源

- [官方技术报告、Fig5/6/10–12、gallery 归档](../../sources/sites/lightmanip-0.md)
- [API 协议、公开客户端代码及仿真仓状态核查](../../sources/sites/lightmanip-0-api.md)
