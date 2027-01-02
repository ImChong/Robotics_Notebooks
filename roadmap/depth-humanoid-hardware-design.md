# 人形整机硬件设计（Humanoid Hardware Design）

**首屏导读**：

- **为谁**：想从任务需求做到一台能上电、能跑控制、能交付的人形整机的人。
- **路径**：Stage 0–6 · 指标与三大预算 → 构型与机械布局 → 结构详设 → 电气与配电 → EMC 与板级落地 → 通信与时序 → 整机集成验收。
- **纵深路线**：[运动控制主路线](motion-control.md)的整机硬件底座分支；[力矩电机设计纵深](depth-torque-motor-design.md)交付"一个可信的关节"，本路线交付"一台可信的机器"。

## 按目标选读

<a id="study-guide"></a>

- **起步**　会算静力矩和功率时，先查[整机配电](../wiki/concepts/robot-power-distribution-architecture.md)，用同一条任务轨迹核对质量、峰值功率和控制延迟三项预算。
- **任务选读**　配电与急停先看[分级保护测试](#lab-d06)。T3 分单足、双足记录制动后位移，超限即失败。T4 支撑台架和整机分列，分别核验驱动响应与机构停稳。
- **研究复现**　按[下肢衍生式设计](../wiki/entities/paper-humanoid-leg-generative-design-dynamics.md)从静载选型走到动态复核。固定材料、边界和跳跃轨迹，减重前后峰值应力和第一阶固有频率能否同时达标？
- **带回主线**　给 [M08](motion-control.md#module-m08) 交版本对应的预算表、保护时序、实测范围和未验证工况。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>指标与三大预算<br/><em>质量 / 功率 / 延迟</em>"]
  S1["<b>Stage 1</b><br/>构型与机械布局<br/><em>DoF 分配 / 传动布置 / 惯量</em>"]
  S2["<b>Stage 2</b><br/>结构详设与验证<br/><em>材料 / FEA / 公差装配</em>"]
  S3["<b>Stage 3</b><br/>电气架构与配电<br/><em>母线 / DCDC / 线束 / 安全回路</em>"]
  S4["<b>Stage 4</b><br/>EMC 接地与落板<br/><em>屏蔽 / 回流与等电位 / PDU 板</em>"]
  S5["<b>Stage 5</b><br/>通信分域与时序<br/><em>拓扑 / 同步 / 延迟预算</em>"]
  S6["<b>Stage 6</b><br/>整机集成与验收<br/><em>bring-up / 标定 / 模型交付</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
  S2 -.->|模态不足| S1
  S4 -.->|噪声超标| S3
  S6 -.->|实测惯量与延迟| S0

  classDef stage fill:#142a3a,stroke:#16a085,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5,S6 stage
```

## 这条路径怎么用

- 目标读者是要**负责一台整机**的硬件负责人 / 系统工程师 / 机器人总体——不是"选一台电机装上"，也不是"把关节做透"，而是让**机械、电气、通信三条链在同一台机器上互不打架**
- 需要基础力学与电路直觉（静力学、材料许用、直流电路、数字通信）；FEA、EDA 与实时系统的工具会随阶段补
- 每个阶段有前置知识、核心问题、推荐读什么、推荐做什么、学完输出什么
- 三条设计链在本站的知识入口分别是 [人形整机机械布局设计](../wiki/concepts/humanoid-mechanical-layout-design.md)、[机器人整机配电架构](../wiki/concepts/robot-power-distribution-architecture.md)、[机器人整机通信架构](../wiki/concepts/robot-onboard-communication-architecture.md)——本路线是这三页的**学习顺序展开版**：它们回答"每条链要设计什么"，本路线回答"按什么顺序把三条链学成能交付一台机器的能力"

**和主路线的关系：**
- 本路线位于主路线 L0–L2 之下的**整机硬件底座层**，任意阶段可切入；建议在主路线 L2（动力学）前后进入，此时"质心高度""摆动惯量""力矩延迟"已经从抽象符号变成硬件指标
- 与 [力矩电机设计纵深](depth-torque-motor-design.md) 是**上下级关系**：那条路线做到"给 1 Nm 就是 1 Nm 的关节模组"，本路线把 N 个模组连成"能站住、能供电、能同步、能维护"的整机；Stage 3 的功率预算与 Stage 5 的延迟预算，正是那条路线 Stage 6 交付物的整机侧约束
- [Sim2Real 纵深](depth-sim2real.md) 消费本路线 Stage 6 的交付物：实测惯量、关节摩擦、总线延迟与执行器模型——硬件交付的不只是机器，还有它可仿真的数字副本

---

## Stage 0 整机指标与三大预算

### 前置知识
- 刚体静力学与功率/能量的基本换算
- 直流电路（电压、电流、功率、压降）
- 会用表格做工程预算（Excel / Python 皆可）

### 核心问题
- 从任务（负载、步速、连续工作时长、工作环境）怎么反推整机身高、质量、关节数与续航
- **质量预算**：整机 60/80/100 kg 各意味着什么，腿部质量占比多少才不会陷入质量惩罚螺旋
- **功率预算**：脉冲负载与平均功率差多少倍，电池 C-rate 与母线跌落如何进入指标
- **延迟预算**：从传感到力矩的总延迟允许多少，才配得上目标力控/接触带宽
- 三大预算之间怎么互相换：减 2 个自由度换到多少质量与多少成本

### 推荐读什么
- [足式机器人未来十年：使命就绪综述](../wiki/entities/paper-legged-robots-mission-readiness.md) — 结构/热/电源协同设计以及持续物理能力与使命资源预算的重要性。
- [Humanoid Hardware 101：七类子系统技术地图](../wiki/overview/humanoid-hardware-101-technology-map.md) — 先建立部件与成本全景
- [Actuator 102 · 01：负载与质量螺旋](../wiki/overview/humanoid-actuator-102-load-and-mass-spiral.md) — 质量预算为什么是第一约束
- [轮式与双足人形机器人部署选型](../wiki/comparisons/wheeled-vs-biped-humanoid-deployment.md) — 先用现场通行约束、操作包络、能源热负载与每合格件成本筛轮式 vs 双足构型，再定整机自由度与三大预算
- [Query：主流人形机器人硬件对比](../wiki/queries/hardware-comparison.md) 与 [Query：人形硬件选型指南](../wiki/queries/humanoid-hardware-selection.md) — 用真实机型校准自己的指标
- [控制环路延迟建模](../wiki/formalizations/control-loop-latency-modeling.md) — 延迟预算的形式化写法
- [接触力环带宽](../wiki/concepts/contact-force-loop-bandwidth.md) — 延迟预算的下游消费者

### 推荐做什么
- 挑一台公开参数的整机（Unitree G1 / Berkeley Humanoid Lite / ODRI 等，见 [开源人形硬件](../wiki/entities/open-source-humanoid-hardware.md)），反推它的三大预算，并指出它在优化什么
- 给自己的目标机型写三张一页纸预算表：质量分配（按子系统）、功率分配（峰值/连续/同时率）、延迟分配（按链路段）

### 学完输出什么
- 一份**整机指标书**：身高/质量/DoF/负载/续航/动态等级 + 三大预算表
- 能对任何整机参数表说出"这三个预算里它把余量放在了哪儿"

---

## Stage 1 构型与机械布局：把指标翻译成骨架

### 核心问题
- 自由度往哪儿分配：腿 6、腰 1–3、臂 6–7、颈 2、手 6–22，各自换来什么能力、要付多少成本与可靠性
- 执行器往哪儿放：串联直驱简单可标定，近端集中（连杆 / 腱绳 / [行星滚柱丝杠](../wiki/concepts/planetary-roller-screw-humanoid-leg-actuation.md)）低惯量但运动学耦合
- 质心高度、前后偏置与摆动腿惯量怎么定，它们如何进入 LIP/ZMP 与 DCM 的可行域
- 走线通道、拆装顺序、单关节可换性——为什么这些必须在布局阶段就占位

### 推荐读什么
- [人形整机机械布局设计](../wiki/concepts/humanoid-mechanical-layout-design.md) — 本阶段主线知识页
- [人形并联/连杆关节运动学](../wiki/concepts/humanoid-parallel-joint-kinematics.md) 与 [人形腿部行星滚柱丝杠直线驱动](../wiki/concepts/planetary-roller-screw-humanoid-leg-actuation.md)
- [iCub 腕部六构型比较（Shah et al., 2019）](../wiki/entities/paper-icub-wrist-mechanisms-comparison.md) — 从 Gimbal / mk.2 到球面五六杆、OmniWrist 与 Quaternion 的工作空间与耦合取舍；Stage 1 的腕部减重、传动和机构选型参考
- [动力学仿真驱动的人形下肢衍生式设计](../wiki/entities/paper-humanoid-leg-generative-design-dynamics.md) — 电液混合 5-DoF + EHA/电机分工的布置实例
- [刚-软混合链路人形](../wiki/entities/paper-rigid-soft-hybrid-link-humanoid.md) — 东京大学的刚-软混合人形研究：以 PCS 描述柔性腿部构件，结合逆运动学与主动柔顺优化；跳跃/行走为仿真验证，实验验证限于单、双支撑站立平衡。
- [Agility Robotics（ATRIAS→Cassie→Digit 5 机械布局演化）](../wiki/entities/agility-robotics.md) — 从叶簧被动动力学（Digit 3）到刚性连杆（Digit 4）再到摆线传动 + `Heel→Ankle→Knee` 分级冲击柔顺与协作安全质量代价（Digit 5 `129 kg` / `23 kg` 负载）的一线商业整机取舍
- [电调机械阻抗仿生腿](../wiki/entities/paper-bioinspired-leg-electrical-impedance.md) — 软静电执行器的快速局部阻抗调制，导轨落地台架而非完整整机；结果与电磁伺服软件阻抗区分。
- [Actuator 102 · 02：旋转-直线分离架构](../wiki/overview/humanoid-actuator-102-split-architecture.md)
- [Qmini（Unitree 11-DoF 3D 打印双足研究平台）](../wiki/entities/qmini.md) — 基于 11 个 Unitree 8010 电机的模块化 3D 打印开源双足平台（`unitreerobotics/Qmini` 硬件资料 + `vsislab/RoboTamer4Qmini` Isaac Gym RL 训练与真机控制链）
- [人形膝/腿主承力链为何通常避开谐波减速器](../wiki/concepts/humanoid-knee-harmonic-drive-limits.md) — 膝/踝主承力关节优先解决冲击载荷谱、柔轮疲劳寿命、动态刚度与远端惯量，PRS 直线 / 摆线 RV / 低减速比 QDD 三条常见替代路线对照
- [灵巧手关节传动与微型减速结构选型](../wiki/concepts/dexterous-hand-joint-transmission-selection.md) — 从手指毫米级约束出发对照多级微型行星（含 6–8 mm 目录效率/背隙纠偏）、微型谐波、摆线、蜗杆/丝杠及远置腱绳 vs 关节内置复合架构
- [谐波减速器效率计算：轻载、温度与热预算](../wiki/concepts/harmonic-reducer-efficiency.md) — 传动方案定型前，按关节负载谱核算实际效率和持续散热而非套额定值
- [关节反驱性与准直驱透明性](../wiki/concepts/joint-backdrivability.md) — 辨析反驱力矩、双向效率耦合、摩擦反射与自锁边界，对照行星/3K/谐波/RV/摆线混搭选型（含 Zane Hub #435 多处标准与论文指标勘误）
- [LIP/ZMP](../wiki/concepts/lip-zmp.md) 与 [Capture Point / DCM](../wiki/concepts/capture-point-dcm.md) — 布局参数在控制里以什么形式出现
- [连杆与转子惯量](../wiki/concepts/robot-link-and-rotor-inertia.md) 与 [URDF 机器人描述](../wiki/concepts/urdf-robot-description.md)
- [RoboBuilder：真机视频反馈在环的智能体软硬件协同设计](../wiki/entities/paper-robobuilder-agentic-co-design.md) — MIT：给定零件库存、障碍与真机视频反馈迭代优化机械结构与控制策略

### 推荐做什么
- 用任意 CAD（含 [文本生成 CAD](../wiki/concepts/text-to-cad.md) 类工具做草案）画一版单腿布局的两个方案：全旋转关节 vs 近端集中，算出各自摆动腿惯量与腿部质量占比
- 拿一份开源整机 URDF，脚本统计各连杆质量与惯量，画出质量沿链分布图，看它把重量堆在哪
- 把自己的布局导出成 URDF，在 MuJoCo/Isaac 里跑一次被动摆动，检查惯量是否合理

### 学完输出什么
- 一版**整机布局方案**：DoF 表、执行器位置图、质量分布图、摆动腿惯量与质心高度
- 一份与 CAD 版本绑定的 URDF，仿真与实物从一开始就同源

---

## Stage 2 结构详设与验证：强度、刚度、公差

### 核心问题
- 材料怎么选：铝合金骨架、钢耐磨件、镁钛与复材减重各在什么位置划界
- 三张判据表怎么做：静强度（最恶劣工况 + 安全系数）、疲劳（百万级行走循环）、模态（最低阶固有频率 vs 力控目标带宽）
- 公差链怎么收：哪些面影响运动学与轴系对齐必须收紧，哪些可以放开；零位标定基准怎么留
- 跌倒与冲击工况怎么设计：不是"不许倒"，而是"倒了之后哪些件是可消耗件"

### 推荐读什么
- [Hardware 101 · 01：机身与材料](../wiki/overview/humanoid-hardware-101-chassis-materials.md) 与 [Hardware 101 · 03：直线传动与轴承](../wiki/overview/humanoid-hardware-101-linear-transmission-bearings.md)
- [人形整机机械布局设计](../wiki/concepts/humanoid-mechanical-layout-design.md) 的 L4 一节（刚度/强度/公差三张判据表）
- [动力学仿真驱动的人形下肢衍生式设计](../wiki/entities/paper-humanoid-leg-generative-design-dynamics.md) — 跳跃工况 → 衍生式连杆 → FEA/疲劳/模态/重仿真闭环
- [机器人结构模态分析](../wiki/concepts/robot-structural-modal-analysis.md) — 固有频率 / 振型 / 阻尼比三件套：串联悬臂构型的低阶模态常落在 10 Hz 量级且随姿态漂移，比静强度更早卡死轨迹精度与力控带宽；试验 FRF 与仿真 MAC 怎么对账、激励–模态频率如何在设计期分离
- [机器人结构静刚度与末端变形预算](../wiki/concepts/robot-structural-static-stiffness-deformation-check.md) — 从 TCP 精度反推零件/关节/结合面静变形预算，手算 + FEA + 实测对账；含悬臂梁案例的数量级勘误。
- [机器人动刚度](../wiki/concepts/robot-dynamic-stiffness.md) — 在频域 `K_d(ω)` 上打通关节传动、连杆结构、阻尼、位姿雅可比、伺服闭环与地基六环归因链，衔接锤击试验与颤振边界（含伺服刚度公式勘误）。
- [Query：机器人结构 FEM/FEA 仿真何时该上、如何做收敛与可信度验证](../wiki/queries/engineering-fem-fea-simulation-selection.md) — 区分手算足够与必须上 FEA 的工程临界线、网格收敛与试验对账步骤
- [机器人关节轴承选型](../wiki/concepts/robot-joint-bearing-selection.md) 与 [机器人关节模组轻量化设计](../wiki/concepts/robot-joint-module-lightweight-design.md) — 关节交变冲击下的交叉滚子/角接触轴承选型与模组结构–热减重权衡
- [Actuator 102 · 06：工业执行器陷阱](../wiki/overview/humanoid-actuator-102-industrial-actuator-trap.md) — 货架件按平方律失效的机械原因
- ISO 1101 / ASME Y14.5（几何公差）、ISO 286 / ISO 2768（配合与未注公差）— [ISO 检索入口](https://www.iso.org/search.html?q=1101)
- [机器人关节模组尺寸链设计与校核](../wiki/concepts/joint-module-tolerance-stack.md) — 以装配后间隙、跳动与角度误差为封闭环，沿功能基准校核加工、装配与冷热态公差累积

### 推荐做什么
- 对一个承力件（大腿骨架或踝部支架）做完整三件套：静强度 FEA、疲劳评估、约束态模态分析，把最低阶频率写在图纸上
- 给一条腿做公差链分析：从髋安装面到足底，累加加工与装配误差，看足端位置误差有多大、需要多少标定来吃掉
- 装配一次并记录工时与拆装难点，反过来改布局

### 学完输出什么
- 一套**可制造的结构图纸包**：材料、关键公差、表面处理、紧固与防松方案
- 一份结构验证报告：安全系数、疲劳结论、最低阶模态频率与它对力控带宽的含义

---

## Stage 3 电气架构与配电：让几十个关节同时爆发而不掉压

### 核心问题
- 能量链怎么排：电芯 → BMS → 预充与主回路 → 高压母线（典型 48/60 V）→ PDU 分路 → 分域 DC/DC → 负载
- 上电与掉电时序怎么定：涌流、使能顺序、掉电时关节如何不失力自由落体
- 保护怎么分级：BMS 级 / 母线级 / 分路级 / 板级，故障如何就地隔离而不拉停整机
- 线束怎么设计：载流与温升、压降预算、屏蔽与双绞、跨关节段的弯折寿命
- **急停后整机会怎样？** 区分急停请求（E-Stop）、驱动器安全力矩关断（STO）和机构实际停止。关断驱动力矩后，双足机器人仍可能因惯性或失去支撑而倾倒
- 对照 IEC 60204-1 的停止类别 0/1/2，理解为何急停应按风险评估选用类别 0 或 1

### 推荐读什么
- [机器人整机配电架构](../wiki/concepts/robot-power-distribution-architecture.md) — 本阶段主线知识页
- [Hardware 101 · 05：能源与计算电子](../wiki/overview/humanoid-hardware-101-power-compute-electronics.md)
- [Query：人形机器人电池与热管理指南](../wiki/queries/humanoid-battery-thermal-management.md) — 配电损耗与整机热链路
- [人形机器人整机热管理](../wiki/concepts/humanoid-whole-body-thermal-management.md) — 从任务谱拆解关节、驱动、电池与计算损耗，协调冷却、降额与安全退化
- [机器人安全状态机](../wiki/concepts/robot-safety-state-machine.md) — 硬件安全回路与软件降级的分工
- [安全控制纵深](depth-safe-control.md) Stage 4 — 对照不同支撑姿态下的失衡风险与分级验证流程
- IEC 60204-1（停止类别）、ISO 13849-1（PL）、ISO 13482（服务机器人安全）— [IEC 检索](https://webstore.iec.ch/) · [ISO 检索](https://www.iso.org/search.html?q=13849)

<a id="lab-d06"></a>

### 推荐做什么
- 画一版整机配电原理图与保护选型表，标出每条分路的额定电流、保护阈值与监测点
- 用 Stage 0 的功率预算估算母线跌落，计入电池内阻、线阻与母线电容。按姿态、负载和保护条件预先规定驱动状态、停止时间上限、允许位移与中止措施
- **T3 仿真**　分别在单足、双足支撑时触发停机，记录最终姿态和是否倾倒
- **T4 台架实测**　仅在有独立机械支撑、防坠保护和人员隔离的受控台架上试验。先验证急停链路，确认复位后不会自动重启，再逐级加载，复测多关节同步阶跃下的母线跌落与线束温升
- 用同一时钟记录急停触发、驱动状态变化与机构停止三个时刻，并测量停止距离。若驱动响应异常、停止时间或位移超限，或防坠装置接住机体，立即中止，排除故障后再复测
- **研究选做**　在同一仿真模型中比较立即撤力与受控减速后撤力，观察最大倾角和停止距离随支撑相位的变化

### 学完输出什么
- 一套**配电设计包**：原理图、保护选型表、上电时序图、线束线号表
- 按[主路线验收分级](motion-control.md#practice-evidence)填写**整机保护测试表**。仿真列出各工况的姿态与倾倒风险。台架另附峰值母线跌落、线束温升、急停响应与机构停止时间、位移和复位测试记录。分别判定安全回路与机构表现，未实测项标为待验证

---

## Stage 4 EMC、接地与板级落地：让传感器在关节全速时依然干净

### 核心问题
- 噪声从哪来：逆变器 PWM 开关沿沿电机线与结构传播，共模是主要形式
- 接地怎么规划：区分功率/信号回流、机身屏蔽与保护接地，按频段、隔离边界和等电位条件确定连接；机身结构地与母线负极的关系必须全局统一，不能把单点汇合作为所有链路的通用答案
- 敏感链路怎么保护：磁编码器、IMU、力/力矩与触觉传感器按接口和厂商要求选屏蔽端接；EtherCAT/Ethernet 的双端大面积低阻抗端接及环流处置，不能一律替换为单端接地
- PDU 与转接板怎么落到自己的板子上：分路开关、电流监测、连接器与散热
- 怎么验证：IEC 61000-4 系列抗扰、CISPR 系列发射预测试，以及最实用的判据——关节全速时传感器噪声底有没有抬起来

### 推荐读什么
- [机器人整机配电架构](../wiki/concepts/robot-power-distribution-architecture.md) 的「EMC 与接地」一节
- [KiCad](../wiki/entities/kicad.md) 与 [Altium Designer](../wiki/entities/altium-designer.md) — 原理图 → layout → 制造输出工具链
- [OpenPE](../wiki/entities/openpe.md) — 板级原型可在同一个项目中审核 Agent 改动、查看瞬态与 EMC 几何提示，再回到 KiCad 与实测验证。
- [力矩电机设计纵深 Stage 4](depth-torque-motor-design.md) — 驱动板功率级与采样链路的板级细节（本阶段是它的整机侧对偶）
- [磁场定向控制（FOC）](../wiki/concepts/field-oriented-control.md) — 理解噪声源的机理
- [IPC 标准（IPC-2221 / IPC-2152 载流与温升）](https://www.ipc.org/)
- [Sabi Nimbus-1](../wiki/entities/sabi-nimbus-1.md) — 可用于学习低幅值传感器电容耦合、噪声预算与硬件/下游模型验收的差别，并非人形关节硬件或医疗认证。
- [Beckhoff · EtherCAT/Ethernet 屏蔽说明](https://infosys.beckhoff.com/content/1033/ethernetcabling/1952414987.html) — 双端低阻抗端接、避免长尾辫及等电位/RC 环流处置的接口实例；其他传感器须回到各自厂商要求

### 推荐做什么
- 画出整机接地拓扑图，逐条线束标注"功率/信号/屏蔽"属性、端接位置与方式、隔离/等电位条件及厂商依据，再用噪声与错误计数验证
- 自绘一版 PDU 或传感器汇聚板，走完原理图 → layout → 打样 → bring-up
- 在 Stage 3 验证过的受控台架上，从静止到允许转速逐级比较 IMU 噪声密度、编码器抖动与 CAN 错误计数

### 学完输出什么
- 一张全局**接地与屏蔽约定图**，团队按它接线而不是各自发挥
- 一份 EMC 现状报告：噪声底对比数据 + 已知敏感链路清单与缓解措施

---

## Stage 5 通信分域与时序预算：把"能通"做成"能按时通"

### 核心问题
- 三层分域怎么切：硬实时关节域 / 高带宽传感器域 / 软实时运维计算域，各自截止时间与失效后果
- 关节域选型与拓扑：多路 [CAN-FD](../wiki/concepts/can-fd.md) 还是单链 [EtherCAT](../wiki/concepts/ethercat-protocol.md)，负载率与拓扑顺序各是什么风险
- 时钟怎么统一：EtherCAT 分布式时钟（亚微秒）/ PTP（微秒）/ 硬件触发 + 时间戳标定，各用在哪一层
- 端到端延迟预算怎么分段、怎么实测：抖动直方图与最坏值比均值重要多少
- 通信异常怎么降级：连续丢帧 N 次之后关节保持、受控下蹲还是 STO

### 推荐读什么

- [LiDAR 与深度相机选型及融合](../wiki/comparisons/lidar-depth-camera-selection.md) — 传感器带宽、硬件时钟与整机失效验收预算。
- [机器人整机通信架构](../wiki/concepts/robot-onboard-communication-architecture.md) — 本阶段主线知识页
- [CyberBeast 关节软件栈](../wiki/overview/cyberbeast-joint-software-stack.md) — SDK、ROS 2、SLCAN 与 CAN Bootloader 分层及时间预算边界
- [JointSDK（纯 C99 协议栈）](../wiki/entities/cyberbeast-jointsdk.md) · [JointROS（lifecycle + ros2_control）](../wiki/entities/cyberbeast-jointros.md) · [USB2CAN SLCAN 固件](../wiki/entities/cyberbeast-canable2-n32.md)
- [CAN vs EtherCAT 关节总线选型](../wiki/comparisons/can-vs-ethercat-joint-bus.md) 与 [电机驱动器底软通信协议总览](../wiki/overview/motor-drive-firmware-bus-protocols.md)
- [Query：EtherCAT 主站优化指南](../wiki/queries/ethercat-master-optimization.md) 与 [Query：实时运控中间件配置指南](../wiki/queries/real-time-control-middleware-guide.md)
- [时钟同步算法](../wiki/concepts/clock-synchronization-algorithms.md) 与 [DDS 通信机制](../wiki/concepts/dds-communication.md)
- [RTOS 与实时调度](../wiki/concepts/rtos-realtime-scheduling.md) 与 [控制/推理频率解耦](../wiki/concepts/control-inference-frequency-decoupling.md)
- [硬件抽象层 Query](../wiki/queries/hardware-abstraction-layer.md) — 通信细节如何被封装给控制层

### 推荐做什么
- 画一版整机通信分域图与拓扑图，算出关节域带宽占用（双向）与传感器域带宽，标注每段时钟来源
- 搭一条真实链路（≥2 个驱动器 + IMU），用 GPIO 翻转 + 示波器测端到端延迟，采上万周期出抖动直方图与最坏值
- 在仿真或驱动功率级禁用的隔离台架上模拟断链、噪声和总线过载，核对降级动作与诊断计数器

### 学完输出什么
- 一份**通信架构文档**：分域图、拓扑图、带宽表、延迟预算表、降级策略表
- 一组实测数据：端到端延迟均值/P99/最坏值、时间戳对齐误差、总线错误计数基线

---

## Stage 6 整机集成、bring-up 与验收交付

### 核心问题
- 首次上电按什么顺序做：限流上电 → 单关节使能 → 全关节零位标定 → 站立 → 走 —— 每一步的中止判据是什么
- 标定链怎么串：关节零位、连杆参数、IMU 安装偏置、足底力传感器、相机外参
- 整机验收测什么：站立/行走/负载/续航/热/连续运行时长/跌倒后可恢复性
- 交付给控制与 RL 团队的到底是什么：机器 + 数字副本（URDF/MJCF、执行器模型、延迟参数）+ 已知边界清单
- 可靠性与可维护性怎么量化：平均故障间隔、单关节更换工时、易损件清单

### 推荐读什么
- [电机测功机](../wiki/concepts/motor-dynamometer.md) 与 [力矩电机设计纵深 Stage 6](depth-torque-motor-design.md) — 关节级验收如何汇总到整机
- [Query：现场机器人排障](../wiki/queries/field-robotics-troubleshooting.md) — 真机故障的分布决定验收项优先级
- [NavBot-EN01 桌面双轮足](../wiki/entities/navbot-en01.md) — 用一个小样机梳理板卡与供电核查、传感器和舵机标定、平衡与遥操作分层；不作为人形量产验收方案。
- [系统辨识](../wiki/concepts/system-identification.md) 与 [执行器网络](../wiki/methods/actuator-network.md)、[Implicit/Explicit 执行器建模](../wiki/concepts/implicit-explicit-actuator-modeling.md) — 把整机实测变成可仿真模型
- [机器人系统工程纵深](../wiki/overview/hub-systems-engineering.md) — 部署、可观测性与 OTA 的整机侧接口
- GB/T 43200（机器人一体化关节性能与试验方法）— 一手资料索引
- [人形机器人量产工程能力](../wiki/concepts/humanoid-mass-production-engineering.md) — 验收之后的那一步：三大核心件（谐波 / PRS / 无框力矩电机）工艺定型、良率 S 曲线与 CPK 门槛、供应链一致性与 ISO/IEC 可靠性体系，以及汽车 PPAP、3C MES 的跨行业迁移——样机与资本不等于量产
- [机器人关节演进与部署瓶颈](../wiki/overview/robot-joint-evolution-and-deployment.md) — 上下肢传动脉络、热漂移与安装态降额、30 关节串联失效测算、线束弯折疲劳及类比汽车电驱的 OEM/ODM 供应链分工
- [具身智能商业护城河与工程验收口径](../wiki/concepts/embodied-ai-commercial-moat-engineering-metrics.md) — 验收与商业尽调的六层标尺：LCC/TCO、Weibull/$L_{10}$ 与带分母现场可用率/接管记录、硬件绑定数据闭环、末端快换、FPY/RTY 直通率及 ISO 10218:2025 / EU 2023/1230 合规时间线
- [国内外具身智能机器人进厂技术路线与场景差异对照](../wiki/comparisons/factory-embodied-robot-routes-cn-vs-overseas.md) — 将演示/实训/部署三层口径、有效作业效率 $\eta$ 公式、六项导入协议指标与中外标杆一手实测数据放到同一张工程表对照

### 推荐做什么
- 汇总 [PCB 设计](depth-pcb-design.md)的板级上电记录和 Stage 3 的整机保护测试表，按[人形测试流程](../wiki/concepts/humanoid-testing-workflow.md)编写分级上电检查单
- 在机械支撑和防坠保护下，按姿态、负载复验停机响应。逐项核对驱动状态、停止时间与位移，记录中止原因和复测结果。安全回路和机构停止两项都达到预定判据后，再进入有防护的站立和行走测试
- 建整机测试矩阵：空载/负载站立、定速行走、上下坡、连续运行 1 h 的温度与母线曲线
- 把实测惯量、关节摩擦、总线延迟写回仿真模型，在 MuJoCo/Isaac 里复现真机的阶跃响应与步态

### 学完输出什么
- **T3 仿真**　交付测试矩阵、停机风险记录和待实测清单
- **T4 整机实测**　交付**整机验收报告**，附三大预算实测值与目标值、测试矩阵和保护复测结果、已知边界与易损件清单
  - 附与实物对齐的**数字副本**（URDF/MJCF + 执行器与延迟参数），供 Sim2Real 复用
  - 附分级上电操作规程与维护手册，记录每步的中止判据与复测要求

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 指标与质量/功率/延迟三大预算 | [Humanoid Hardware 101 技术地图](../wiki/overview/humanoid-hardware-101-technology-map.md) · [控制环路延迟建模](../wiki/formalizations/control-loop-latency-modeling.md) |
| Stage 1 | DoF 分配、执行器布置、惯量分布 | [人形整机机械布局设计](../wiki/concepts/humanoid-mechanical-layout-design.md) · [机器人关节方案选型](../wiki/concepts/robot-joint-scheme-selection.md) |
| Stage 2 | 强度、疲劳、模态与公差链 | [Hardware 101 · 机身与材料](../wiki/overview/humanoid-hardware-101-chassis-materials.md) · [结构公差仿真工具链](../wiki/concepts/structure-tolerance-simulation-toolchain.md) |
| Stage 3 | 母线、DC/DC、线束、安全回路 | [机器人整机配电架构](../wiki/concepts/robot-power-distribution-architecture.md) · [人形线束类型与防护](../wiki/concepts/humanoid-wire-harness-types-protection.md) |
| Stage 4 | EMC、接地、PDU 落板 | [KiCad](../wiki/entities/kicad.md) · [力矩电机纵深 Stage 4](depth-torque-motor-design.md) |
| Stage 5 | 分域、拓扑、同步、延迟预算 | [机器人整机通信架构](../wiki/concepts/robot-onboard-communication-architecture.md) |
| Stage 6 | bring-up、标定、验收与模型交付 | [电机测功机](../wiki/concepts/motor-dynamometer.md) · [现场排障 Query](../wiki/queries/field-robotics-troubleshooting.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 三条设计链的知识主页：[机械布局](../wiki/concepts/humanoid-mechanical-layout-design.md)、[配电架构](../wiki/concepts/robot-power-distribution-architecture.md)、[通信架构](../wiki/concepts/robot-onboard-communication-architecture.md)；本路线是它们的学习顺序展开版
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [力矩电机设计](depth-torque-motor-design.md) — 关节级底座，本路线的直接上游
  - [传统模型控制](depth-classical-control.md) — 消费本路线交付的质心高度与惯量参数
  - [遥操作](depth-teleoperation.md) — 整机通信延迟与力反馈接口的下游用户
  - [Sim2Real](depth-sim2real.md) — 执行器与整机参数如何进仿真
  - [机器人建模与数字孪生](depth-robot-modeling-digital-twin.md) — 直接消费本路线 Stage 1/6 的 CAD 装配体与实测参数，完成 URDF/MJCF/USD 管线、V&V 与 SIL/HIL 孪生闭环
  - [PCB 设计](depth-pcb-design.md) — Stage 3/4 配电板、PDU 与通信/驱动载板的原理图、Layout 与 EMC 落板上游基础
- 关联知识页：
  - [Humanoid Hardware 101：七类子系统技术地图](../wiki/overview/humanoid-hardware-101-technology-map.md)
  - [Humanoid 执行器 102：八章技术地图](../wiki/overview/humanoid-actuator-102-technology-map.md)
  - [硬件通信与协议纵深](../wiki/overview/hub-communication.md) · [机器人系统工程纵深](../wiki/overview/hub-systems-engineering.md)
  - [Query：人形机器人硬件选型指南](../wiki/queries/humanoid-hardware-selection.md) · [Query：主流人形机器人硬件对比](../wiki/queries/hardware-comparison.md)
  - [开源人形机器人硬件](../wiki/entities/open-source-humanoid-hardware.md)
  - [人形结构设计工程师的跨专业知识地图](../wiki/overview/humanoid-structure-engineer-cross-discipline-map.md)

## 参考来源

- [人形整机机械布局设计](../wiki/concepts/humanoid-mechanical-layout-design.md)、[机器人整机配电架构](../wiki/concepts/robot-power-distribution-architecture.md)、[机器人整机通信架构](../wiki/concepts/robot-onboard-communication-architecture.md)
- [Humanoid Hardware 101 系列](../wiki/overview/humanoid-hardware-101-technology-map.md) 与 [Humanoid 执行器 102 系列](../wiki/overview/humanoid-actuator-102-technology-map.md)
- GB/T 43200-2023 机器人一体化关节性能及试验方法
- 电机测功机常用资料：GB/T 43200、IEC 60034-2-1、Magtrol 手册、ODrive 开源对拖、AIP 关节对拖
- IEC 60204-1（机械电气设备与停止类别）、ISO 13849-1（安全相关控制部件 PL）、ISO 13482（个人护理机器人安全）、IEC 61000-4 系列（EMC 抗扰）
- ISO 11898 系列（CAN/CAN-FD）、ETG.1000 系列（EtherCAT 与分布式时钟）、IEEE 1588（PTP）
- Kato et al., WABOT-1（早稻田大学，1973）— 首台全尺寸人形整机集成，本方向的起点里程碑
- Wensing et al., *Proprioceptive Actuator Design in the MIT Cheetah*（IEEE T-RO 2017）— 近端集中布局与低惯量腿部设计范式
