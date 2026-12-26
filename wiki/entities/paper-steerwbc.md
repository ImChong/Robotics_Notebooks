---
type: entity
project_id: steerwbc
title: "SteerWBC: Precise and Steerable Whole-Body Control for Humanoids"
tags: [paper, humanoid, whole-body-control, loco-manipulation, reinforcement-learning, sim2real, unitree-g1, pku, bigai, sdu, bit, ustc, buaa, tsinghua]
status: complete
updated: 2026-12-27
arxiv: "2612.40660"
project: https://steerwbc.github.io/
code: https://github.com/SteerWBC/steerwbc.github.io
weights: https://steerwbc.github.io/live/policy.onnx
summary: "SteerWBC 用命令依赖奖励、航向坐标系位姿误差和掩码目标-状态 Transformer 训练 29 自由度 G1 的稀疏关键点全身执行器；1,383 未见仿真动作腕误差约 7 mm，实机外部动捕条件下回放 53/60、闭环操作 41/60。"
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./paper-kit-keep-in-touch.md
  - ./paper-anchor-1.md
  - ./paper-scaling-bfm-humanoid.md
  - ./paper-mimicnow.md
  - ./paper-gr00t-n1-7.md
  - ./bones-seed.md
  - ./mimiclite.md
  - ./paper-hifi-umi.md
sources:
  - ../../sources/papers/steerwbc-arxiv-2612-40660.md
  - ../../sources/sites/steerwbc.md
  - ../../sources/repos/steerwbc-browser.md
original:
  - ../../sources/papers/steerwbc-arxiv-2612-40660.md
---

# SteerWBC：精确且可操控的人形全身控制 / Precise and Steerable Whole-Body Control for Humanoids

## 一句话定义

将外部示范或上层视觉策略的少数关键点位姿变为人形机器人的全身关节目标，让未指定的身体部分自主协作，而不必在部署时重定向完整人体动作。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Jingze Zhang、Ziyu Meng、Dianyi Yang、Min Yang、Haoyu Shao、Xianhao Wang、Zimeng Yuan、Song-Chun Zhu、Baoxiong Jia、Siyuan Huang |
| 机构 | 北京大学（PKU）、北京通用人工智能研究院（BIGAI）通用人工智能国家重点实验室、山东大学（SDU）、北京理工大学（BIT）、中国科学技术大学（USTC）、北京航空航天大学（BUAA）、清华大学（Tsinghua） |
| 论文 | [arXiv:2612.40660v1](https://arxiv.org/abs/2612.40660v1)，2026-12-24 提交，IEEE 拟投，未核实录用 |
| 本体 | Unitree G1，29-DoF 身体控制，夹爪独立通道 |
| 公开资料 | [项目与交互演示](https://steerwbc.github.io/)；[浏览器代码](https://github.com/SteerWBC/steerwbc.github.io)；[ONNX](https://steerwbc.github.io/live/policy.onnx)；[主研究仓（仅 README）](https://github.com/zhangjingze21/SteerWBC)；完整训练与部署待论文接受后发布 |

## 英文缩写速查

| 缩写 | 英文全称 | 作用 |
|---|---|---|
| WBC | Whole-Body Control | 以身体协调支持任务 |
| FK | Forward Kinematics | 从基座和关节状态求当前关键点位姿 |
| PPO | Proximal Policy Optimization | 非对称 actor-critic 强化学习 |
| GAE | Generalized Advantage Estimation | 两路价值目标的优势估计 |
| PD | Proportional-Derivative | 关节位置目标的低层反馈 |
| UMI | Universal Manipulation Interface | 手持夹爪采集跨本体操作示范 |

## 为什么重要

同一执行器既能承接只有腕位姿的人类示范，也能承接由高层策略决定移动站位的骨盆和腕目标。相比只做局部参考形状跟踪，世界系误差直接影响抓取与放置；余下身体冗余自由度应服务支撑和运动，而不是强行复刻无关轨迹。

## 核心原理

1. **语料构建：** MotionDecode 与 BONES-SEED G1 重定向语料中仅选日常走动及低至正常速度操作；mjlab 全身 tracker 重放，剔除摔倒、严重穿透，使用重放状态；76.8h 训练与9.8h独立动作族测试，再加14.1h仿真全向步行形成90.9h训练集。80:20是训练采样比例。高速跑、舞蹈、杂技被排除。
2. **按命令调整奖励：** 六点 P、H、L、R、LA、RA；训练的八个 mask 是骨盆、单左腕、单右腕、双腕、骨盆加左腕/右腕/双腕、全六点。命令点用精确位置与旋转奖励，支撑身体用粗引导，未命令臂不被任意轨迹束缚。腕位置粗尺度0.30m、细尺度0.04m，避免初期过窄奖励失去梯度。两路 critic 学习跟踪和正则，结合 GAE；PPO 从头训练，不需教师蒸馏。
3. **显式世界系反馈：** FK 依赖已定位骨盆与关节编码器。以骨盆水平投影为原点、仅 yaw 为旋转，保留高度并去除机身俯仰横滚耦合。将世界系期望位置与当前点位置差转到航向系；姿态目标 6D 表示、误差轴角3D。该反馈需要可用全局/共享坐标定位，非仅 IMU 的纯本体策略。
4. **目标-状态 Transformer：** 每个关键点共享目标 MLP，关节和根历史由两个 MLP 表示；三层、宽128、4头、约1M参数，屏蔽未激活 slot 的 K/V，关节 token 解码29关节位置偏移。训练200Hz物理、50Hz控制，以摩擦、PD、质量、时延、噪声、推扰、单手0–2kg载荷随机化。

```mermaid
flowchart TD
 A["动捕参考与筛选"] --> B["mjlab 重放和过滤"]
 B --> C["90.9h 训练语料"]
 C --> M["按命令 mask 分配监督"]
 M --> R["精确跟踪 + 支撑引导 + 正则"]
 R --> PPO["非对称 PPO"]
 G["稀疏世界系 6D 目标"] --> F["航向系转换与显式误差"]
 S["定位 + 关节反馈"] --> F
 F --> T["掩码 Target-State Transformer"]
 S --> T
 PPO --> T
 T --> O["29 关节目标，50Hz"]
 O --> PD["底层 PD 与本体"]
 PD --> S
```

## 工程实践：浏览器真实输入输出（源码固定版本）

官网标 Coming Soon 的是完整研究实现，已经可下载并实际运行浏览器推理模型。固定网页仓提交 [fd8d09f8](https://github.com/SteerWBC/steerwbc.github.io/tree/fd8d09f8183f2917de217dda88df8003d257768f)，`live/config.json` 与 `controller.js` 给出原始向量 **1192 个 float32**，分三输入，不是单张量拼接。

| 输入名 / 零基半开索引 | 维度和含义 |
|---|---|
| policy [0,21) | 7个历史点 × 3，根系角速度 |
| policy [21,42) | 7×3，投影重力 |
| policy [42,245) | 7×29，关节角（浏览器直接读取） |
| policy [245,448) | 7×29，关节速度 |
| policy [448,535) | 3×29，最近合成动作 |
| policy [535,556) | 7×3，定位差分并平滑的根线速度，转入根系 |
| command [105k,105k+99) | 每个关键点 k，11时刻 × (3位置+6旋转) |
| command [105k+99,105k+105) | 当前点3位置误差 + 3轴角误差 |
| link_mask [0,6) | 六点激活；未激活 slot 105维全零，模型内归一化 |
| action [0,29) | raw actor mean；包装器处理未指定臂、动作延迟和平滑，再按 default_joint_pos + scale × action 得到仿真目标 |

状态历史步距 [0,1,2,3,4,8,16]，目标时刻 [-8,-4,-2,0,1,2,3,4,8,16,32]，策略 dt=20ms，对应最远历史0.32s、目标前0.16s与未来0.64s。头顶由 torso_link 加旋转后的 offset 得到。预览配置另有 root_and_feet 和 five_keypoints 两个 mask，不代表论文额外训练或评测结论。关节名和索引是软件张量顺序，不等于 SDK 电机 ID；标准真机频率需另验。

```mermaid
sequenceDiagram
 participant U as Playground
 participant W as sim-worker
 participant C as SteerWBCController
 participant O as ONNX Runtime WASM
 participant M as MuJoCo WASM
 U->>W: 选择模式与目标
 W->>M: 读取本体状态
 W->>C: inputs与目标窗口
 C-->>W: policy556 command630 mask6
 W->>O: session.run
 O-->>W: action29
 W->>C: accept
 loop 四个物理子步
  W->>C: substep
  C-->>W: 29关节位置目标
  W->>M: ctrl和mj_step
 end
 M-->>W: 更新后状态
 W-->>U: 渲染与误差
```

**实际核验：** 网站发布 4,059,193 bytes ONNX，下载的模型和六个核心网页文件与固定 Git tree blob 一致。本地 Node CPU 用官方 WASM runtime，以合成静止状态分别跑十种网站配置，全部输出 [1,29] 有限；包装器的输入维度、未激活 slot 置零和四子步通过。未运行完整 MuJoCo 闭环、未测实时推理延迟、未部署真机。浏览器使用 setInterval 20ms 且避免重入，50Hz 是名义频率，不是实测硬实时。

## 实验结果与证据边界

| 试验（论文表号） | 结果与条件 |
|---|---|
| 1,383条9.8h未见动作（III） | 双腕7.22mm vs ScaleBFM-XL49.89mm；骨盆+双腕7.11mm vs47.53mm；六点7.02mm vs Anchor1 global20.01mm（原生接口非同一指令）|
| 单腕可达（图4） | 足固定、20mm/5度持续阈值，垂直范围0.77→1.25m（+63%） |
| 跨来源腕追踪（IV） | EgoDex左/右25.60/14.92mm、HiFi-UMI5.79/5.66mm、H1-2 3.87/9.39mm；SR≥99.94%，阈值0.4m/1.2rad连续5帧，非毫米抓取验收 |
| SIMPLE 358条回放（V） | 总体88.8% vs Anchor1 75.7%、ScaleBFM-M 44.4%、SONIC v1.1 17.0%；SteerWBC在 PickBetweenTables 和 CarryBox 非第一 |
| Isaac Sim 固定 GR00T N1.7（VI） | 三任务每控制器每任务50个相同起点；84%/78%/98%，均值86.7% vs Anchor1 56.0%；禁止迈步，不等同自由移动任务 |
| G1真机（VII） | 三任务各100条手持 UMI 示范；外部动捕定位、标定夹爪偏置；回放53/60=88.3%、闭环41/60=68.3%；逐任务闭环80%/65%/60%；实机回放误差11.1–15.9mm、2.9–3.6度 |
| 消融（VIII） | 腕误差7.06→11.36mm（无航向系位姿误差）；只保留粗奖励时骨盆6.24→12.49mm；同参 masked MLP腕7.69mm |

真机 GR00T N1.7 每任务微调，腕相机 RGB + 本体感知输出 20Hz 的0.80s相对位姿块，转世界系并重采样至50Hz，由 SteerWBC 执行。不是同一个未经微调的 VLA 做三任务。相同起点的对照缺少逐回合配对明细，不能从汇总率直接计算配对显著性。

## 结论

SteerWBC 的主要价值是把任务相关空间精度与可变稀疏接口组合在同一低层策略，而非单纯扩大网络。

- 同一上层策略和起点下先比较低层控制器，再比较端到端任务成功率。
- 保留显式位姿误差并核对目标、定位及 FK 的坐标和时间，误差消融比换 Transformer 更显著。
- 区分 50Hz 策略、200Hz 仿真、20Hz 高层轨迹和实际通信频率。
- 在目标硬件上重新评估可达、载荷和接触，不能直接照搬浏览器配置。

## 与已有全身控制器对比及局限

- [KIT](paper-kit-keep-in-touch.md) 以冻结 SONIC 加逐任务接触残差解决多物体抓握维持，SteerWBC 则用单个通用控制器执行稀疏位姿；前者验收负荷和抓握几何，后者主要验收位置/姿态与操作结果。两者不曾做同条件比较，7mm 仿真腕误差不能推得 KIT 式接触保持成功。
- 2026-12-27 复核：浏览器仓新提交 [23bca441](https://github.com/SteerWBC/steerwbc.github.io/tree/23bca441ec3575d9cfc752db73c3d1ed71c812d7) 更新资源缓存与加载；config、controller、ONNX、scenarios blob 均未变化，修改后的 worker/playground 语法通过，未以新网页重跑闭环。主研究仓仍仅 README。

- [MimicNow](paper-mimicnow.md) 面向高覆盖参考动作跟踪和极快训练；SteerWBC 专注可变稀疏目标、全球定位反馈和低速操作精度，未报告相同训练时长或全套动作库零失败。
- [Anchor 1](paper-anchor-1.md) 采用固定五点、全局反馈及 token 接口；[ScaleBFM](paper-scaling-bfm-humanoid.md) 同样是掩码模型但仍对全身参考施加奖励。不同参考接口的指标须分开。
- 训练/数据完整性、原始评测日志、硬件部署和自研许可尚未公开；网站的独立 ONNX 不等于可商用开源训练系统。未指定臂在论文释放跟踪，浏览器多数模式另外有 ±0.15 残差裁剪；不可把网站包装器与训练代码完全等同。

## 关联页面

- [全身动作跟踪](../methods/whole-body-motion-tracking.md) · [移动操作](../tasks/loco-manipulation.md) · [GR00T N1.7](paper-gr00t-n1-7.md)
- [BONES-SEED](bones-seed.md) · [MimicLite](mimiclite.md) · [HiFi-UMI](paper-hifi-umi.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [原始论文全文核读](../../sources/papers/steerwbc-arxiv-2612-40660.md)
- [官网与浏览器真实源码核对](../../sources/sites/steerwbc.md)

- [固定浏览器仓库与接口实测](../../sources/repos/steerwbc-browser.md)

## 推荐继续阅读

- [原始论文](https://arxiv.org/pdf/2612.40660v1)
- [官方浏览器演示](https://steerwbc.github.io/)
