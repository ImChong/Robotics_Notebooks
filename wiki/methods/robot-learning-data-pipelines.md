---
type: method
tags: [robotics, data, learning]
status: complete
updated: 2026-12-29
summary: "把原始机器人记录转换为语义一致、时间对齐、可复现的 episode 和训练窗口，并隔离评测分布。"
sources:
  - ../../sources/sites/robot-learning-data-pipelines-primary.md
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
original:
  - ../../sources/sites/robot-learning-data-pipelines-primary.md
related:
  - ../entities/other-hand.md
  - ../entities/dataset-open-agentic-robotics.md
  - ../entities/paper-hi-h2h.md
  - ../entities/painode-085-bridgedatav2.md
  - ../entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md
  - ../entities/leejy2006-plumb.md
  - ../entities/webdataset.md
  - ../entities/nvidia-dali.md
  - ../entities/nvidia-nvdec.md
  - ../concepts/robot-data-supervision-signal-types.md
  - ../concepts/open-x-embodiment.md
  - ../concepts/lerobot-dataset-v3.md
  - ../tasks/teleoperation.md
  - ./robot-policy-learning.md
---

# 机器人学习数据管线 · Robot Learning Data Pipelines

## 一句话定义

把不同传感器与控制循环产生的原始机器人记录，转成可追溯、可验证且可按任务划分的学习样本，而不丢失动作含义、时间关系和轨迹边界。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| RLDS | Reinforcement Learning Datasets | 以 episode 和有序 step 为中心的数据约定 |
| OXE | Open X-Embodiment | 多来源、多本体机器人数据集合，不等同于某个模型的训练混合 |
| TFDS | TensorFlow Datasets | 可存储、注册和读取 RLDS 格式数据集的工具 |
| FPS | Frames Per Second | 视频采样率，不能直接代替机器人命令的频率 |
| PTP | Precision Time Protocol | 在设备支持时同步时钟；不消除采集链路的固定延迟 |

## 为什么重要

坏数据有时能通过训练张量的形状检查。例如图像比标签落后一帧、左右手顺序颠倒、用世界系的位姿差替代工具系增量。损失仍可能下降，但策略第一次闭环就会朝错方向运动。先锁定数据契约，比换更大的模型更容易定位这类错误。

## 主要技术路线（核心机制）

```mermaid
flowchart LR
  A["传感器观测、机器人状态、命令"] --> B["记录源时钟、坐标系、标定和来源"]
  B --> C["时序对齐和动作语义转换"]
  C --> D["构造 episode 和有效性掩码"]
  D --> E{"数据校验和离线回放"}
  E -->|失败| F["隔离并记录拒绝原因"]
  E -->|通过| G["按轨迹或采集组划分"]
  G --> H["训练集拟合归一化并制作采样窗口"]
  G --> I["冻结独立的验证与评测集合"]
```

1. **采集层保留事实**：分别记录图像采样、状态测量、命令发送时间；保留来自遥操作、专家策略、脚本或仿真的标签。不要把收到数据包的时刻当采样时刻，也不要混用发出命令和真实执行量。
2. **规范层保留语义**：记录动作单位、坐标系、旋转表示、控制模式、关节顺序及夹爪开闭极性；区分传感器缺失与观测数值等于零。RLDS 约定了 episode 结束标记及最后一步字段有效性；LeRobotDataset v3 则把多 episode 装入共享文件，用元数据恢复边界。容器选择不免除接口映射。
3. **采样层隔离泄漏**：先按 episode、采集会话或目标泛化轴划分，再切观察历史与动作块。若目标是新场景泛化，同一场景不能只随机拆帧到训练与评测；统计量、过滤规则及版本写入发布清单。

## 源码运行时序图

**不适用**。README 的 Data 分类链接到不同数据集与采集工作。没有将这些条目串接为可执行的一条采集、清洗、分发流水线。

> 核对依据（2026-12-07，静态阅读）：[`chonghanqin/Awesome-Agentic-Robots@6a4038a3`](https://github.com/chonghanqin/Awesome-Agentic-Robots/tree/6a4038a38d19e9b5331b9d5e62a4360866db8c8c) 的 [`README.md`](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/6a4038a38d19e9b5331b9d5e62a4360866db8c8c/README.md)。

## 工程实践

| 关口 | 最少验收 |
|---|---|
| 采集回放 | 在少量不同条件的轨迹中叠加图像时间、命令和实际运动，检查丢帧、跨钟漂移、动作变化是否对应下一状态。 |
| 动作契约 | 用一个方向明确的位移和一次夹爪开闭做往返转换；归一化和反归一化之后应回到原单位。按本体分别记录限幅和无效维度。 |
| 边界与覆盖 | 检查零长度/截断 episode、训练窗口不跨段，报告每来源/任务的有效轨迹数、缺失模态和失败轨迹比例。 |
| 可复现 | 固定数据版本、校准及转换器版本、拆分清单和采样权重；明示采集者许可、数据使用范围和去标识规则。 |
### 训练输入快路径：TAR 分片、硬解与张量预处理

[WebDataset](../entities/webdataset.md) 把相机视频、索引与动作元数据按样本键打包为 TAR；[NVIDIA DALI](../entities/nvidia-dali.md) 可以从分片读出编码视频字节，调度解码和 GPU 预处理；[NVDEC](../entities/nvidia-nvdec.md) 是其中一种受硬件支持的视频解码路径，不负责读取 TAR 或计算归一化。

例如，同一个轨迹窗口的 `window42.mp4` 和 `window42.json` 在同一分片。DALI 的 TAR reader 读编码组件，再交给内存视频解码算子；应用仍要用 JSON 的时间戳将帧对齐到机器人动作。TAR 字节索引与视频帧索引分开。固定分辨率、采样策略和有效样本后再比较有效样本/秒、p95 批等待、GPU 空转、CPU 和显存；不能把单独的解码 FPS 当作训练吞吐。


## 局限

同一种格式无法自动纠正延迟或不兼容的控制语义；不同站点的视频、传感器采样率及复位分布仍可能不可比。上线验收不能只检查下载成功、磁盘大小或离线损失。

## 关联页面

- [Other hand](../entities/other-hand.md)：用关节独立活动与图像全局变化审计相机语义，错配疑似项仍需核对画面和关节命名。

- [OAR](../entities/dataset-open-agentic-robotics.md)：跨来源机器人 Agent 记录的实际上下文、资格及坐标审计。

- [Hi-H2H](../entities/paper-hi-h2h.md) — 把同步人类全身运动和第一视角视频用作中期训练，比较不同动作监督空间及真机示教成本。

- [BridgeData V2](../entities/painode-085-bridgedatav2.md) 与 [DROID](../entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)：对照同构机器人采集的技能/场景多样性、动作时间尺度、语言覆盖与失败标注。

- [Plumb](../entities/leejy2006-plumb.md)：面向采集交付包的结构、时间戳和标定检查。

- [Open X-Simulation](../entities/oxs-trajectory-collaboration.md)：跨模拟器操作轨迹征集；重点看动作语义、成功标签和来源能否互通。

- [ReEnact](../entities/paper-reenact.md)：把人类视频转成任务规范，分开验证语义、物理与标签，再扩增多视角数据。
- [ESpaDa](../entities/espada.md)：区分单帧空间标注、人工审核与机器人动作监督。

- [机器人数据监督信号](../concepts/robot-data-supervision-signal-types.md)与[遥操作](../tasks/teleoperation.md)：理解不同采集方式提供什么监督。
- [Open X-Embodiment](../concepts/open-x-embodiment.md)与[LeRobotDataset v3](../concepts/lerobot-dataset-v3.md)：比较跨源混合和可定位 episode 的存储设计。
- [机器人策略学习流程](./robot-policy-learning.md)：从可追溯样本到闭环评估。

## 参考来源

- [RLDS、Open X-Embodiment 与 LeRobotDataset 一手归档](../../sources/sites/robot-learning-data-pipelines-primary.md)。

## 推荐继续阅读

- [RLDS：格式及数据转换](https://github.com/google-research/rlds#dataset-format)
- [LeRobotDataset v3：文件布局和流式读写](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)

### 近期工作（2026-12-16）

- [用共享行为 token 混合训练人类与机器人数据](../entities/paper-ego-mint-policy.md)
- [JEPA 操作策略的非官方复现](../entities/open-solved-jepa.md)

## 近期研究与实现

- [BrainCo CoMaR RevoHuman](../entities/dataset-brainco-comar-revohuman.md) 与 [BrainCo Teleop RevoTron](../entities/dataset-brainco-teleop-revotron.md)：分别检查人类逐指实测触觉和机器实测/命令流、多频采样时间戳、轨迹级索引和不同商用许可。

围绕人类视频迁移、数字孪生、触觉监督与分布式数据采集，可在已有原始论文详情中分层核对（并非同一实验的横向排名）。

- [Ego2Dex](../entities/paper-ego2dex.md)：人类第一视角手部与机器人灵巧手映射的共享潜动作空间，仍需要目标机器人后训练。
- [Raiden 2.0](../entities/paper-raiden-bimanual-toolkit.md)：双臂遥操作数据与数字孪生评测，先核相同初始条件、任务评分与真机相关性。
- [Touch-AoE](../entities/paper-touch-aoe.md) 与 [4DTac](../entities/paper-4dtac.md)：区分真实同步触觉监督、视觉推断的相对触觉与仿真接触监督，勿混为直接力测量。
- [DROID](../entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md)：同构移动采集站、每场景任务随机化、版本化数据与标定作为分布式采集参照。


- [FOCUS：按动作可观测性筛选机器人示范](../entities/paper-focus-observability.md)：判断示范里决定动作的线索是否真的出现在部署策略能看到的输入中。
- [DexLoop：边缘执行与云端异步真机后训练](../entities/paper-dexloop.md)：让机器人侧继续实时执行和收集纠错样本，云端独立更新策略并回传版本。
