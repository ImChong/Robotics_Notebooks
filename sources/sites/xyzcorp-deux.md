# DEUX（XYZ Corp · 半人形服务机器人产品页）

- **类型：** 产品 / 项目站（商业服务机器人）
- **收录日期：** 2026-07-27（2026-12-08 实时页面与公开代码仓库复核）
- **产品页：** <https://xyzcorp.imweb.me/DEUX>
- **公司主站：** <https://xyzcorp.imweb.me/>
- **公司 ABOUT：** <https://xyzcorp.imweb.me/about>（2026-12-08 核查：原 `/93` 路径已返回 404，迁移至 `/about`）
- **TECHNOLOGY：** <https://xyzcorp.imweb.me/technology>（2026-12-08 核查：原 `/tech` 路径已返回 404，迁移至 `/technology`）
- **代码（URDF 描述包）：** <https://github.com/xyz-brainx/deux_description>（Apache-2.0，仅含机器人 URDF/xacro、STL 网格、RViz 与 ROS 2 launch 配置；无 BrainX 模型权重或控制源码）
- **联系：** contact@xyzcorp.ai（2026-12-08 页脚更新，原 `contact@xyzcorp.io`）
- **核对范围：** 2026-12-08 通读 `https://xyzcorp.imweb.me/DEUX`、`/about`、`/technology` 全部英文公开文本，并核查网页直链的 `github.com/xyz-brainx/deux_description` 仓库目录与 README。
- **通读：** 已完成
- **说明：** 韩国 **XYZ（(주)엑스와이지 / XYZ Corp）** 的 **半人形（semi-humanoid）双臂移动服务机器人 DEUX 1.0** 产品页；配套 **Glove X** 数据采集手套与 **Brain X** 行为/智能栈。

## 一句话

面向零售/办公/医院/家庭的 **真店数据驱动 Physical AI 服务机器人**：三指手 + 1:1 Glove X 零样本重定向采集，Brain X 持续学习；官网宣称含 BrainX 与一轮任务建模的预购价位。

## 为什么值得保留

- **产业侧「三指 + 手套 1:1」样本**：与 [Sunday ACT-2 / Memo](../../wiki/entities/sunday-robotics-act2.md) 的家务三指叙事并列，但强调 **手套–手接触点对齐 → 免后处理 retarget** 的采集飞轮。
- **移动双臂服务机器人规格可引用**：高度可调、万向移动基座、CAN-FD 1 kHz、ROS 2 / Python SDK 叙事；便于与开源/学术平台对照选型。
- **闭源商业 Physical AI 闭环案例**：真店数据 → Glove X 多模态采集 → Brain X（IL/RL/对话动作）→ 门店试点，适合写进遥操作/模仿学习产业对照，而非复现入口。

## 项目页核查（步骤 2.5 · 2026-07-27 首核 / 2026-12-08 复核）

| 核查项 | 结论 |
|--------|------|
| **DEUX 页导航 / Footer** | ABOUT（`/about`）、TECHNOLOGY（`/technology`）、ROBOT、BARISBREW、DEUX、STORAGY、CONTACT、SNS（Instagram / Medium） |
| **开放代码（2026-12-08 更新）** | `/DEUX` 页面已直接链出 [`github.com/xyz-brainx/deux_description`](https://github.com/xyz-brainx/deux_description)（Apache-2.0，`pushed_at: 2026-07-20`），公开 URDF/xacro 身体与左右手模型、STL 网格、RViz 与 Gazebo 配置（ROS 2 Jazzy） |
| **模型与软件边界** | **核心策略与数据未开源** — `xyz-brainx` 组织下仅此 1 个描述仓；**BrainX**（2026-12 `/technology` 页说明基于 NVIDIA Isaac GR00T N1.6 扩展，并自称叠衣时间降幅 >50%）的训练/推理源码、权重、Glove X 固件与真店数据集均未公开 |
| **2026-12 网站变更注记** | 原 `/DEUX` 规格表头笔误「Total 30 DoF」在现页面已修正为 **Total 32 DoF**；`/about` 新增 2026-08 与 Galaxea（BrainX）、2026-10 供货 NVIDIA 实训项目 10 台 DEUX 及 3,000 种非语言表情展示等里程碑；原 `/93` 与 `/tech` 链接均已 404 |

- **代码：** 仅公开机械描述包 <https://github.com/xyz-brainx/deux_description>（Apache-2.0）；BrainX 训练/推理与控制闭源
- **数据集：** **未公开**（真店 / Glove X 多模态数据为 proprietary）
- **模型 checkpoint：** **未公开**（BrainX / behavior models）

## 公开信息要点（产品页归纳）

### 定位与场景

| 项 | 内容 |
|----|------|
| 产品名 | **DEUX**（半人形服务机器人；ABOUT 时间线称 **DEUX 1.0**） |
| 叙事 | *Physical AI trained on real-store data*；「从开店到打烊」零售工作流自动化 |
| 场景 | **Retail**（补货、清桌、开闭店）、**Office**（清桌、摆椅、递文件）、**Hospital**（陪护/移动辅助叙事）、**Home**（家务） |
| 配套 | **Glove X**（1:1 配对数据采集）、**Brain X**（行为模型 + agentic AI） |

### 四要素（产品页）

1. **User-Centered Design** — 全感官交互设计  
2. **Service robot** — 日常空间共处  
3. **Glove X** — Physical AI 数据采集装置，与 DEUX **1:1 配对**  
4. **Brain X** — 行为模型与持续进化智能  

### 机器人规格（产品页 Spec 表）

| 字段 | 宣称值 |
|------|--------|
| 外形尺寸 | W **530** × D **652** mm |
| 高度 | **900–1550** mm（可调） |
| 重量 | Base **35** kg / Robot **25** kg / Total **60** kg |
| 关节 | 表头写 **Total 30 DoF**，分项为 **7DoF 臂×2 + 7DoF 灵巧手×2 + 1DoF 升降 + 3DoF swerve 移动基座**（分项合计 **32**；营销文案另写 **32 DoF** — **以分项与营销 32 为准，表头 30 疑为笔误**） |
| 电池 | **24 V / 60 Ah（1,440 Wh）** |
| 臂展 / 工作范围 | Range of Motion **501** mm |
| 负载 | 单臂 **5.5** kg / 双臂 **11** kg |
| 控制 | **1,000 Hz CAN-FD** |
| 软件 | **ROS 2**、Python、DEUX Controller |
| 算力 | **NVIDIA Thor 另售（optional）** |
| 移动 | **360°** 全向；交互强调自然连接 |

### Glove X（采集装置）

| 能力 | 宣称 |
|------|------|
| 形态 | 独立系统：**无需外接 PC / 线缆**；板上 **1 kHz** 高速数据处理 |
| 同步架构 | 单 MCU 同步：**7** 关节角 + **3** 指尖压力 + **2** 路视觉；全链路延迟 **&lt; 50 ms** |
| 视觉 | 高分辨率双相机 + **220°** 超广角；**MIPI CSI-2** |
| 关节跟踪 | 磁编码器 **7-DoF @ 1,000 Hz**，精度公差 **0.5°**；可与 **Meta Quest** 双手 3D 跟踪结合 |
| 触觉 | **3** 通道指尖压力，**83.3 Hz** |
| 重定向 | **Zero-shot retargeting**：手套与机器人手接触点 **1:1**，宣称 **无需后处理校正** 即可供模仿学习 |

### Brain X（TECHNOLOGY 页摘要）

- 机器人动作模型框架：融合 **robot foundation models + RL + IL**  
- **System 1 / System 2** 按任务复杂度切换；System 2 为多模态机器人 agent（感知/推理/人机交互）  
- 层级/组合式 RL 编排子策略；**Voice X** 对话动作模型；人类运动模仿 / 视频 retarget 叙事  
- 另有 **TwinX**（Unity 实时数字孪生遥操作）、**Glass X**（眼镜式采集）等生态组件（本 ingest 以 DEUX 页为主，仅作交叉备注）

### 预购价（产品页 Pre-order，USD）

| SKU | 标价 |
|-----|------|
| Mobile DEUX | **$39,900** |
| DEUX | **$29,900** |
| Glove X（每只） | **$3,900** |

说明：含 **BrainX + 一轮任务建模**；**NVIDIA Thor 算力另售**。

### 公司时间线（`/about` 与 DEUX / Physical AI 相关）

| 日期 | 事件 |
|------|------|
| 2026-01 | Series B **KRW 130 亿**；合办 ROSCon Korea 2026 |
| 2026-04 | 发布双臂半人形 **DEUX 1.0** |
| 2026-06 | 与 **NVIDIA** Physical AI Training Program（AI Campus）合作等 |
| 2026-07 | **DEUX 1.0** 启动商业门店试点部署 |
| 2026-08 | 与 **Galaxea** 签署 BrainX 机器人智能合作 MOU |
| 2026-10 | 供货 **10 台 DEUX** 用于 NVIDIA 实训项目；展示支持 3,000 种非语言表情的社交智能版本 |

## 交叉链接

- Wiki 实体：[xyz-deux.md](../../wiki/entities/xyz-deux.md)
- 对照：[sunday-robotics.md](../../wiki/entities/sunday-robotics.md)、[sunday-robotics-act2.md](../../wiki/entities/sunday-robotics-act2.md)、[handumi.md](../../wiki/entities/handumi.md)
- 任务 / 对比：[teleoperation.md](../../wiki/tasks/teleoperation.md)、[data-gloves-vs-vision-teleop.md](../../wiki/comparisons/data-gloves-vs-vision-teleop.md)
