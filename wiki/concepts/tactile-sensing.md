---
type: concept
tags: [perception, manipulation, contact-rich, hardware, sensing]
status: complete
updated: 2026-12-12
related:
  - ../entities/paper-visualforce.md
  - ../entities/rhoda-dva-tactile-sensing.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../queries/contact-wrench-closed-loop.md
  - ./contact-rich-manipulation.md
  - ./visuo-tactile-fusion.md
  - ../methods/humanoid-transformer-touch-dreaming.md
  - ../tasks/manipulation.md
  - ../methods/visual-servoing.md
  - ../queries/tactile-feedback-in-rl.md
  - ../entities/paper-tacrefinenet-tactile-grasp-refinement.md
  - ../entities/paper-vtap-gripper.md
  - ../entities/paper-taco-tactile-sensor-benchmark.md
  - ../entities/paper-softvtbench.md
  - ../entities/humantouch.md
  - ../entities/awesome-touch.md
  - ../entities/tipsim.md
  - ../entities/paper-dextacwam.md
  - ../entities/paper-tactilestep.md
  - ../entities/paper-anytouch.md
  - ../entities/paper-anytouch2.md
  - ../entities/eflesh.md
  - ../entities/opentac.md
  - ../comparisons/tactile-scaling-data-infrastructure-2026.md
sources:
  - ../../sources/papers/grifips_science_advances_2026.md
  - ../../sources/papers/contact_dynamics.md
  - ../../sources/papers/humanoid_touch_dream.md
  - ../../sources/papers/tacrefinenet_arxiv_2509_25746.md
  - ../../sources/papers/vtap_gripper_arxiv_2607_15448.md
  - ../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md
  - ../../sources/papers/softvtbench_arxiv_2607_04234.md
  - ../../sources/sites/humantouch-xsparkai.md
  - ../../sources/repos/awesome-touch.md
  - ../../sources/papers/tactilestep_arxiv_2609_28959.md
  - ../../sources/papers/anytouch_arxiv_2502_12191.md
  - ../../sources/papers/anytouch2_arxiv_2602_09617.md
  - ../../sources/papers/eflesh_arxiv_2506_09994.md
  - ../../sources/repos/eflesh.md
  - ../../sources/sites/eflesh-project.md
original:
  - ../../sources/papers/gelsight_sensors_2017_reading_pmc5751610.md
summary: "触觉感知（Tactile Sensing）使机器人能够测量接触面上的法向力和切向力、滑动分布及材质纹理，是实现接触丰富操作和高精度抓取的核心感官。"
---

# Tactile Sensing（触觉感知）

## 一句话定义

**触觉感知 (Tactile Sensing)** 是机器人感知系统中的重要组成部分。如果说视觉（Vision）赋予了机器人远距离和全局的场景理解能力，那么触觉则是机器人与物理世界发生**直接物理交互**时的“兜底”防线。对于接触丰富（Contact-rich）的操作任务，如插拔、灵巧抓取、装配和盲索，触觉感知是不可或缺的。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB | Red-Green-Blue | 彩色图像通道，常与深度 (RGB-D) 配合 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要
- **跨硬件复用与数据 Scaling：** [触觉数据 Scaling 与跨传感器复用对照](../comparisons/tactile-scaling-data-infrastructure-2026.md) 比较六种量测机理、可观测性、标定/安装/时间同步以及可在策略闭环中实际复用的触觉数据接口，避免仅按采样帧数评估触觉基础模型。

- 视觉在手遮挡、近距接触阶段失效，触觉直接测量接触状态，是插拔、灵巧抓取、装配等接触丰富任务的闭环依据。
- 据 GelSight 综述（[通读归档](../../sources/papers/gelsight_sensors_2017_reading_pmc5751610.md)），传统传感器只测接触与力分布；人类还能由触觉获知形状、纹理、柔顺、摩擦并据此调整握力，这类信息机器人尚未充分利用。该文主张几何感知与力感知同等重要。

## 核心原理

以视觉类传感器为例（据 GelSight 综述 `3）：

- **形状**：透明弹性体加反射涂层，内置相机在多方向彩色光下成像，用光度立体求表面法线，再积分（泊松方程）得到高度图；用已知直径小球标定查找表，每个传感器须单独标定。
- **力与扭矩**：涂层下的标记点位移场反映切向形变，法向力使点外扩、剪切力使点平移、面内扭矩使点旋转，幅度大致与载荷成正比；形状变化时比例系数改变，故用 CNN 做与形状无关的力回归。
- **滑移**：软接触下滑移从接触区外围开始，用标记位移分布的熵（或旋转角分布）度量部分滑移程度，设阈值预警。
- 其他路线（压阻 / 电容阵列、六维力矩、磁性）见下文各节；它们的物理机理不同，上述方法不能直接套用（推断）。

## 工程实践

- 每个传感器需单独标定；指尖版 GelSight 用 USB 摄像头约 30 Hz，H.264 编码带来延迟（原文），高频闭环需注意。
- 弹性体越软越灵敏但量程越小，重载场景需更硬的胶（原文）；涂层选择（半镜面 / 哑光）决定光学设计与精度。
- 力估计用 CNN 时训练数据需覆盖多种接触几何，原文报告 R² > 0.9，但整段接触序列仍有几何相关偏差。
- 滑移熵法最适合平面或小曲率接触；复杂形状宜结合形状运动线索（原文）。

## 局限

- 视觉类传感器体积较大、帧率受相机限制；阵列式存在迟滞、温漂；F/T 只给合力（见各路线小节）。
- GelSight 综述的力估计为基本形状上的初步实验，对任意接触几何的泛化未解决；本页其他传感器指标多来自各论文自述，需逐一核实标定条件（推断）。
- 本页的"原文通读"仅覆盖 GelSight 综述这一视觉类路线的一手资料，其余传感器与学习方法以各自来源归档为准。

## 核心感知维度

触觉传感器通常用来测量和估计以下物理量：

1. **三维接触力 (3D Contact Force)**：接触点处的法向压力（Normal Force）和切向摩擦力（Shear Force）。
2. **接触几何分布 (Contact Geometry)**：物体在传感器表面的接触面积、形状和压力分布图。
3. **滑移检测 (Slip Detection)**：通过高频振动或压力中心的快速移动，检测抓取物是否正在滑脱。
4. **材质纹理 (Texture/Compliance)**：通过拖动传感器表面，感知物体的粗糙度和软硬程度。

## 主流传感器技术路线

随着机器人灵巧手的普及，触觉传感器的形态也迎来了爆发：

### 1. 基于视觉的触觉传感器 (Vision-based Tactile Sensors)
- **代表**：GelSight, DIGIT；真机 IL 横评中的 **Daimon** 见 [TacO 基准](../entities/paper-taco-tactile-sensor-benchmark.md)。
- **原理**：在弹性硅胶体内部嵌入一个微型摄像头。当硅胶表面与物体接触发生形变时，摄像头捕捉其内表面的形变图像。
- **优点**：极高的空间分辨率（千万像素级），能捕捉极其精细的纹理和法向深度分布。非常适合直接与端到端（End-to-End）基于视觉的强化学习策略结合。
- **缺点**：体积较大（难以塞入指尖），帧率受限于摄像头（通常在 30-60Hz），存在盲区；**TacO** 显示高分辨率未必翻译为粗操作 IL 的更高成功率。

### 2. 电阻/电容式阵列 (Piezoresistive / Capacitive Arrays)
- **代表**：BioTac, 各种柔性薄膜阵列；夹爪集成例见 [VTAP Gripper](../entities/paper-vtap-gripper.md) 指尖 **FlexiTac**（\(32\times 12\) taxels，与 Fin-Ray 顺应指兼容）；同硬件亦出现在 [TacO](../entities/paper-taco-tactile-sensor-benchmark.md) 与廉价单点 **FSR**、液态金属 **eGain** 同台对比；人手全掌可穿戴例见 [HumanTouch](../entities/humantouch.md)（约 **360** 点/手压阻手套 + 姿态/历史感知标定与生命周期质控；ModelScope 已公开首批数据）。
- **原理**：利用导电聚合物或电容器阵列，当受到压力时，电阻或电容值发生变化。
- **优点**：易于做成柔性贴片包裹在机械手上，成本较低。
- **缺点**：存在迟滞现象（Hysteresis），容易受到温度干扰，长期使用会老化漂移。

- **可定制 3D 触觉皮肤实例：** [OpenTac](../entities/opentac.md) 使用柔性压阻阵列与每四个 taxel 对齐的软凸点，通过四路共模/差分响应分别估计法向力与剪切力；CAD、仿真、跨皮肤数据迁移和自适应读取工具均开放。

- **梯度离子触觉实例：** [GriFIPS](../../sources/papers/grifips_science_advances_2026.md) 以孔径梯度弹性网格调节电极与离子水凝胶的逐级接触。论文摘要报告单通道灵敏度 175.9 kPa⁻¹、线性范围至 360 kPa（R² = 0.997），并扩展为可分辨三轴力的结构；指标的测试条件及代码、数据开放状态仍需核实。

### 3. 多轴力矩传感器 (Multi-axis Force/Torque Sensors, F/T)
- **原理**：通常安装在机械臂的手腕处（Wrist F/T）或指尖内部（如应变片构成的六维力传感器）。
- **优点**：测量极其精准，带宽极高（可达 1000Hz+），是工业阻抗控制（Impedance Control）的标配。
- **缺点**：只能提供一个合力/合力矩点，无法提供接触面上的空间分布信息。

## 磁性微结构触觉实例：eFlesh

[eFlesh](../entities/eflesh.md) 将磁体嵌入可打印 TPU 微结构，以磁力计读数估计接触位置、法向/剪切力和滑移。它代表一种不同于相机式 GelSight/DIGIT 与电阻阵列的磁性软触觉路线：机械结构本身决定可调的顺应性与灵敏度。论文和项目页报告亚毫米接触定位与精细操作结果，但仍需逐个传感器标定。

## 在机器人学习中的应用

- **闭环调节生成策略的抓力：** [TACT](../entities/paper-tact.md) 把触觉反馈接到流匹配噪声的抓力坐标，再插值当前关节动作块；不必等下一次推理才改关节指令。

- **预测式接触世界状态：** [DexTacWAM](../entities/paper-dextacwam.md) 将十指视觉触觉压缩为左右手 latent，与视觉世界模型共同预测接触演化；论文保持触觉输入与动作专家相同的消融中，四任务分数 74.7→26.6，说明触觉条件化不等于触觉世界预测。

在最新的 Robot Learning 研究中，触觉反馈正在成为突破视觉遮挡（Occlusion）瓶颈的关键：

- **跨模态融合 (Cross-modal Fusion)**：将视觉 RGB 特征与 GelSight 图像特征在 Transformer 晚期融合，使得模型在“手遮挡了目标”时，依然能依靠触觉完成插入孔位的微调。
- **作为奖励信号 (Reward Signal)**：在强化学习中，将“维持特定的法向压力范围”且“切向力不超过摩擦锥（Friction Cone）”作为稠密奖励，引导策略学会稳定的抓取。
- **作为预测式辅助目标 (Predictive Auxiliary Target)**：[HTD](../methods/humanoid-transformer-touch-dreaming.md) 在人形机器人行为克隆中预测未来手部力和触觉 latent，使触觉信号不只是输入，而是塑造接触感知表示的训练目标。
- **作为抓取末段伺服输入**：[TacRefineNet](../entities/paper-tacrefinenet-tactile-grasp-refinement.md) 把多指压阻触觉图做成 Siamese 目标条件策略，用腕部 regrasp 闭环精修薄板/圆盘/细杆的局部位姿。
- **作为跨传感器共享表征**：[AnyTouch](../entities/paper-anytouch.md) 将静态图像与动态视频、文本语义和跨传感器配对结合；[AnyTouch 2](../entities/paper-anytouch2.md) 再以 ToucHD 动态数据和显式力变化目标扩展到动态触觉理解。两者是预训练表示工作，不应与可执行策略混为一谈；对应软件与数据入口分别见 [AnyTouch 项目](../entities/paper-anytouch.md) 和 [AnyTouch 2 项目](../entities/paper-anytouch2.md)。
- **作为双足 locomotion 闭环状态（plantar）**：[TactileStep](../entities/paper-tactilestep.md) 将 **足底压力鞋垫** 汇总为法向力、接触面积与 CoP，与 Isaac 仿真 **特征对齐** 后并入 **深度跑酷** actor，用四相位奖励调节 **触地冲击与支撑**（相对仅视觉几何的 Hiking 系基线）。

```mermaid
flowchart LR
    Phys["物理接触交互 (法向压力 / 切向剪切 / 滑移 / 纹理)"] --> Sensors["四类传感路线"]
    Sensors --> S1["视觉类触觉 (GelSight / DIGIT)"]
    Sensors --> S2["压阻与电容柔性阵列 (FlexiTac / OpenTac)"]
    Sensors --> S3["多轴 F/T 传感器"]
    Sensors --> S4["磁性微结构 (eFlesh)"]
    S1 --> Dim["感知输出 (3D 接触力 / 接触几何 / 滑移检测 / 材质纹理)"]
    S2 --> Dim
    S3 --> Dim
    S4 --> Dim
    Dim --> App["学习与控制闭环 (视触融合 / RL 摩擦锥奖励 / 预测辅助目标 / 抓取与足底伺服)"]
```

## 关联页面

- [人工第三拇指的感觉表征研究](../entities/paper-artificial-body-part-sensory-representation.md)：人体佩戴结构自然传递的间接反馈也能支持感觉辨别；不能等同自主机器人读取触觉信号。
- [蜘蛛网启发的抗损柔性触觉传感](../entities/paper-spider-web-soft-sensors.md)：少量边缘电极读出连续导电网，比较定位和断丝后的性能。

- [TipSim（MuJoCo 触觉仿真）](../entities/tipsim.md) — Loong/Universa 阵列触点力读取、参数化传感器误差与 UR5e 分指受力阈值抓取演示；核心插件为闭源二进制。

- [VisualForce](../entities/paper-visualforce.md) — 从柔性夹爪形变估计法向力并标注操作示范。

- [eFlesh（磁性触觉皮肤）](../entities/eflesh.md) — 可调 TPU 微结构 + 磁体/磁力计，学习估计接触力与滑移。

  - [TouchScale](../entities/touchscale.md) — 同步头戴/腕部 RGB 与双手触觉手套的人手视触觉数据集
- [AnyTouch（论文）](../entities/paper-anytouch.md) 与 [项目](../entities/paper-anytouch.md) — TacQuad 与静态–动态跨传感器表示
- [AnyTouch 2（论文）](../entities/paper-anytouch2.md) 与 [项目](../entities/paper-anytouch2.md) — ToucHD 与动态触觉/力表征
- [Query：接触力旋量闭环知识链](../queries/contact-wrench-closed-loop.md) — 触觉是四层闭环链 **① 接触感知/估计层** 的关键模态
- [接触丰富操作 (Contact-Rich Manipulation)](./contact-rich-manipulation.md)
- [视触觉融合 (Visuo-Tactile Fusion)](./visuo-tactile-fusion.md)
- [Tactile Impedance Control (基于触觉的阻抗控制)](../methods/tactile-impedance-control.md)
- [Humanoid Transformer with Touch Dreaming](../methods/humanoid-transformer-touch-dreaming.md)
- [GelSlim 实体（薄片化视觉触觉传感器）](../entities/gel-slim.md)
- [TacRefineNet（论文实体）](../entities/paper-tacrefinenet-tactile-grasp-refinement.md) — 纯触觉抓取精修 / 外在灵巧伺服
- [VTAP Gripper（论文实体）](../entities/paper-vtap-gripper.md) — 指尖 FlexiTac 阵列 + 掌上光学视触主动掌
- [TacO（触觉传感器操作基准）](../entities/paper-taco-tactile-sensor-benchmark.md) — 六传感器 × 三任务真机 ACT 对比；无通用最佳模态
- [SoftVTBench（可变形视触觉安全基准）](../entities/paper-softvtbench.md) — GelSight 仿真栈上 Goal/Safety；触觉抬高软体安全率
- [HumanTouch（人手全掌触觉采集）](../entities/humantouch.md) — 压阻手套 + EMF 手姿 + 多视角 RGB；强调校准/质控与 DcSNR（首批数据已在 ModelScope 发布）
- [Awesome Touch（精选集）](../entities/awesome-touch.md) — 2025–2026 触觉×VLA/WM/WAM 文献索引
- [UVTA（跨本体视触觉动作建模）](../entities/paper-uvta-human-tactile-dexterous-manipulation.md) — 人类可穿戴触觉示范与机器人遥操作联合训练，并用未来触觉预测塑造灵巧操作策略
- [TF²-Steering（触觉预测 + 实时触觉速度场修正）](../entities/paper-tf2-steering-tactile-forecast.md) — 预测触觉与实时触觉共同输出 Δv，修正 Flow Matching 动作专家的生成过程（arXiv:2611.01483）
- [TactileStep（足底触觉跑酷）](../entities/paper-tactilestep.md) — G1 压力鞋垫 + 相位条件 RL；CoRL 2026 Spotlight
- [GhostTac（触觉物理层 EMI 攻击）](../entities/paper-ghosttac.md) — CCS 2026；非接触操纵传感读数，提醒部署侧物理层威胁建模
- [ViTacPhys（视触觉物理属性）](../entities/paper-vitacphys.md) — 人体视触觉示范预测质量/刚度/摩擦并条件化抓取
- [Manipulation 任务](../tasks/manipulation.md)
- [Visual Servoing (视觉伺服)](../methods/visual-servoing.md)
- [Friction Cone (摩擦锥) 形式化](../formalizations/friction-cone.md)
- [Contact Wrench Cone (接触力旋量锥) 形式化](../formalizations/contact-wrench-cone.md)

## 参考来源
- [GriFIPS 论文摘要归档](../../sources/papers/grifips_science_advances_2026.md) — 梯度夹层离子压力传感与三轴扩展
- Yuan, W., et al. (2017). *GelSight: High-resolution robot tactile sensors for estimating geometry and force*.
- [sources/papers/contact_dynamics.md](../../sources/papers/contact_dynamics.md)
- [sources/papers/humanoid_touch_dream.md](../../sources/papers/humanoid_touch_dream.md)
- [sources/papers/tacrefinenet_arxiv_2509_25746.md](../../sources/papers/tacrefinenet_arxiv_2509_25746.md) — TacRefineNet 压阻多指触觉抓取精修
- [sources/papers/vtap_gripper_arxiv_2607_15448.md](../../sources/papers/vtap_gripper_arxiv_2607_15448.md) — VTAP FlexiTac 指尖 + 视触觉主动掌
- [sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md](../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md) — TacO 跨模态触觉传感器真机 IL 基准
- [sources/papers/softvtbench_arxiv_2607_04234.md](../../sources/papers/softvtbench_arxiv_2607_04234.md) — SoftVTBench 可变形视触觉安全基准
- [sources/sites/humantouch-xsparkai.md](../../sources/sites/humantouch-xsparkai.md) — HumanTouch 人手全掌压阻触觉采集系统
- [sources/repos/awesome-touch.md](../../sources/repos/awesome-touch.md) — Awesome Touch 触觉操作策展清单
- [OpenTac 官方项目页与代码](../../sources/sites/opentac-project.md) — 可定制压阻触觉皮肤、剪切凸点与自适应采样生态
- [AnyTouch 论文来源](../../sources/papers/anytouch_arxiv_2502_12191.md) 与 [AnyTouch 2 论文来源](../../sources/papers/anytouch2_arxiv_2602_09617.md)
- [UVTA（arXiv:2609.34182）](../../sources/papers/uvta_arxiv_2609_34182.md) — 跨本体人类触觉示范与机器人灵巧操作联合学习
- [TipSim 官方仓库与示例通读归档](../../sources/repos/tiplab-tipsim.md) — MuJoCo 触点阵列模拟及双指闭环示例（核心插件只提供二进制）
- [TactileStep（arXiv:2609.28959）](../../sources/papers/tactilestep_arxiv_2609_28959.md) — 足底特征级 sim2real + 四相位接触奖励；G1 跑酷真机

## 继续阅读

- [GelSight 综述通读归档](../../sources/papers/gelsight_sensors_2017_reading_pmc5751610.md)
- [视触觉融合 (Visuo-Tactile Fusion)](./visuo-tactile-fusion.md)
- [接触丰富操作 (Contact-Rich Manipulation)](./contact-rich-manipulation.md)
- [Awesome Touch（精选集）](../entities/awesome-touch.md)
