---
type: entity
project_id: giant-swing-dual-arm-robot-2026
doi: "10.1002/adrr.202600008"
original_url: https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adrr.202600008
project: https://ayumuiwa.github.io/giant-swing/
venue: Advanced Robotics Research 2026
institutions: [u-tokyo]
tags: [paper, reinforcement-learning, ppo, dynamic-control, sim2real, bimanual, u-tokyo]
status: complete
updated: 2026-12-25
summary: "将 MEVITA 倒置为 10DoF 真人上身尺度双臂平台，用两套 PPO 分别起摆蓄能和周期旋转，每套先行为探索再机械能塑形；MuJoCo 9/10、真机 2/2 完成 8/12 圈，实机策略切换仍依赖人工，未见任务专用代码。"
original:
  - ../../sources/papers/iwata_giant_swing_adrr_202600008.md
sources:
  - ../../sources/papers/iwata_giant_swing_adrr_202600008.md
  - ../../sources/sites/giant-swing-dual-arm-robot.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/hierarchical-reinforcement-learning.md
  - ../methods/sim2real-transfer-workflow.md
---

# Giant Swing：真人尺度双臂机器人的强化学习大回环

[期刊正式全文](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adrr.202600008) · [DOI](https://doi.org/10.1002/adrr.202600008) · [项目页](https://ayumuiwa.github.io/giant-swing/) · [官方视频](https://youtu.be/XTHxq5QIg0E)

## 一句话定义

将静止悬挂开始的大回环拆为渐增摆荡与连续旋转两个物理阶段，各用一套 PPO 先探索动作，再以躯干近似机械能为奖励细化，实现真机连续整周旋转。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AS | Acceleration Swing | 从静止逐步起摆积累动量 |
| CR | Continuous Rotation | 过杠后周期连续旋转 |
| RL | Reinforcement Learning | 通过奖励学习反馈策略 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| IMU | Inertial Measurement Unit | 机体惯性测量 |
| PD | Proportional-Derivative Control | 关节目标角反馈控制 |
| DoF | Degrees of Freedom | 关节自由度 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 东京大学（The University of Tokyo），JSK Robotics Laboratory |
| 作者 | Ayumu Iwata、Kento Kawaharazuka、Keita Yoneda、Kei Okada |
| 发表 | Advanced Robotics Research e202600008，2026-11-16 正式在线 Early View，CC BY 4.0 |
| 平台 | MEVITA 倒置改造，1093 mm、19.6 kg、10 DoF（每臂 5） |
| 传感 | Livox Mid-360 IMU + 各电机编码器，论文策略未列视觉输入 |
| 训练 / 复现 | Isaac Gym PPO → MuJoCo → 真机，未见大回环任务专用代码、模型和 AS/CR 权重 |

## 为什么重要

人形通常以脚接触地面维持平衡。这里手环悬挂在杠上，身体重心相对固定支撑点大幅运动，重力势能和动能持续交换。与其强迫关节跟踪一条预设轨迹，论文将任务拆成两类动力学目标：先逐渐提高机械能，再维持近似固定机械能，使机器人在顶部慢、底部快。关键是 **奖励描述期望的物理行为，而非每个关节在每个时刻应该在哪**。

## 流程总览

```mermaid
flowchart TB
  M["倒置 MEVITA：双臂＋环手＋单杠"] --> S["Isaac Gym：五边形复合碰撞、摩擦与延迟随机化"]
  S --> AS1["AS-1：速度/腕高探索，600 次迭代"]
  S --> CR1["CR-1：速度/腕高探索，2400 次迭代"]
  AS1 --> AS2["AS-2：机械能参考逐步升高再保持，6200 次迭代"]
  CR1 --> CR2["CR-2：机械能参考恒定，27600 次迭代"]
  AS2 --> A["起摆策略 π_AS"]
  CR2 --> C["旋转策略 π_CR"]
  A --> V["MuJoCo：起摆后切换 CR"]
  C --> V
  V --> R["真机零样本：人工判定摆幅后切换"]
  R --> X["连续旋转与人工停机、比较真实能量曲线"]
```

## 核心机制

### 1. 环手、刚性结构与接触几何

原 MEVITA 双足倒置，将髋/膝/踝重解释为肩/肘/腕：每侧肩 roll/pitch/yaw、肘 pitch 和腕 pitch；肘、腕为并联连杆机构，环手在实验中用螺栓扣合于杠。低减速比电机为 AK10-9/AK70-10。Isaac Gym 单凸包模拟中空环时会错误填充内孔，引入大量不实接触；五块独立凸体长方盒构成五边形是建模与计算效率折中。它不是主动手指抓握、脱手或空中换杠能力。

### 2. 两个策略 × 两阶段奖励

| 策略 | 第 1 阶段：动作获取 | 第 2 阶段：动作细化 |
|---|---|---|
| AS 起摆 | 600 iterations；切向速度、腕高、共同惩罚 | 6200 iterations；机械能随时间先线性升高后恒定 |
| CR 连续旋转 | 2400 iterations；同一类速度/腕高与惩罚 | 27600 iterations；机械能恒定，允许重力自然改变瞬时速度 |

- §4.3.3 Table 2：速度奖励权重 10、腕高 0.1，参考速度 6.5 m/s 来自仿真手调而非实机测量。惩罚包括侧向速度/roll-yaw、左右 pitch 差异、动作率、关节力矩/速度/加速度及限位、碰撞和跌落/失败。
- §4.3.4：把躯干几何中心视为点质量，用动能和重力势能之和的简化参考描述摆荡。**不计算机器人全部连杆与旋转能量，也不代表电能效率已验证**。项目图 AS 参考约 40 J→118 J（约 5 s 后恒定），CR 约 260 J 恒定，均为图中参考读数而非通用机器人参数。第二阶段能量跟踪权重 0.5，新增躯干离杠过近惩罚。
- 训练迭代数来自 Fig.5/官网训练图，各策略训练收敛不同，不代表训练小时数或固定采样步数。只用第 2 阶段的能量奖励从零训练，得到上下振荡而非大回环；能量塑形不能代替探索。

### 3. 策略接口与部署闭环

| 项 | 论文证据 |
|---|---|
| 本体观测 | §4.2 明列躯干角速度、躯干坐标系投影重力、关节角、关节角速度 |
| 维数 | 按四组单帧拼接推算 3+3+10+10=26D；Fig.7/官网控制图还标有 q_base、v_base、ω_base、q_dof、qdot_dof，图为系统信号示意，不能据此断言 actor 的真实维数、索引、归一化或历史栈 |
| 策略输出 | 下一步目标关节角 q_ref，共 10 个关节目标；未公开 model tensor/action scale |
| 策略频率 | 50 Hz（20 ms） |
| 低层 | PD 200 Hz（5 ms），周期比 4；不等于证明每个电机驱动内部伺服频率 |
| 切换 | MuJoCo：开始 10 s 后自动切换；真机：操作员观察，通常至少 5 个摆动周期后人工切换；未有量化阈值或上层学习策略 |

Table 1 的 PD 增益（肩 yaw/roll/pitch、肘 pitch、腕 pitch）：Kp 70/70/100/100/30，Kd 1/1/2/2/0.5。论文报告的是这一设备的设置，并非其他平台安全参数或基座代码中的行走增益。

## 源码运行时序图

**不适用（本论文未公开可运行源码或两套策略权重）。** 以下是论文 Fig.7 的架构还原，不是经源码验证的调用图。

```mermaid
sequenceDiagram
  autonumber
  participant U as 操作员或仿真定时器
  participant R as 双臂机器人与传感器
  participant P as 当前 AS 或 CR 策略
  participant D as PD 控制器
  U->>P: 初始 AS
  loop 50 Hz 策略反馈
    R->>P: IMU 与关节状态
    P->>D: 10 关节 q_ref
    loop 每策略周期对应 4 个低层周期
      R->>D: 关节角与速度
      D->>R: 反馈计算的力矩
    end
  end
  U->>P: 仿真10s后或实机人工判定切换 CR
  P->>D: CR 的目标角
  D->>R: 继续周期旋转
  U->>R: 实验人工停机
```

## 旋转实验与策略消融对比

§5.2、§6，成功标准：**从静止悬挂开始，连续完成 5 次完整旋转**。仿真训练 Isaac Gym，独立 MuJoCo 验证，实机无额外训练；策略切换仍依赖人工。

| Table 3 | MuJoCo Sim2Sim | 真机 Sim2Real |
|---|---:|---:|
| 双策略＋两阶段 | 9/10 | 2/2（8 圈与 12 圈） |
| 不分 AS/CR（单策略） | 0/10 | 0/2 |
| 不做第二阶段塑形 | 0/10 | 未测试（有碰撞风险） |

- 仿真 9 次成功均超过 10 圈；一次失败系切换命令传输失败，并非证明 CR 策略本身失败，但属于整套闭环系统失败。
- 真机两次均在稳定旋转中人工停机，不能把 12 圈当作测得绝对上限或 2/2 外推为普遍 100% 成功率。单策略额外试验借外力起摆约 1 rad 后转了 2 圈，因异响停机，不满足从静止起步 5 圈标准。
- AS 真实能量曲线震荡、并联肘机构进入奇异区，CR 实测旋转周期较短（官网曲线局部读数约 1.2 s vs 仿真 1.7 s）。下落动能有短暂降低，作者联系电机响应延迟、最大力矩附近工作及杠架振动；杠架共振解释为定性观察，尚未定量确认。
- 摩擦随机化 0.3–1.0、连杆质量、初始姿态、观测噪声、动作时延；MuJoCo 摩擦滑动/扭转/滚动为 1.0/0.001/0.0001。实机杠架虽配重 60 kg 仍观察到轻微抬起，说明环境动力学同样影响迁移。

## 结论

两套策略和两阶段奖励使设计者能给 PPO 一个可解释的物理目标，并在真人上身尺度硬件完成连续大回环，而非只靠跟踪一条动捕轨迹。

- 起摆能量增长和整周旋转能量维持是不同动力学目标；单策略在训练环境能旋转，迁移却无法从静止起摆。
- 先探索可行行为，再约束机械能参考；只追求速度易产生激烈冲击，只给能量目标又找不到动作。
- 验收要记录通信切换、机构奇异、接触几何及控制延迟，不能只记录策略 reward 或成功次数。
- 50/200 Hz 是该系统实测方案的报告值；实际复现需要真实状态/动作合约与专用代码，不能直接搬基础 MEVITA 步态策略。

## 工程实践与开放状态

原论文项目页仅公布论文与视频，数据声明为合理请求通讯作者，未发现 AS/CR 权重、训练/部署脚本及修改后环手 URDF/CAD 的公开入口。基础 [MEVITA 仓库](https://github.com/haraduka/mevita) 在 `c32976a31d150a333b9b1fbab456c0b8f5822cdc` 提供 MIT 代码、原双足模型、`models/policy.pt` 和 ROS/CAN/MuJoCo 代码。源码实际为 STANDBY/STANDUP/WALK，观察包含行走命令/站立标志（代码推算 30D），且有防倾倒安全逻辑、不同 PD 增益，不是倒置双臂大回环控制。不要以它的可运行状态声称论文已开源或完成复现。

复现前应首先获得专用 AS/CR 策略与任务模型，明确真实接口、物理限位、接触、通信时钟、人工停止和独立安全验收。现有公开资料仅支持机制比较和仿真设计研究；未进行新训练或真机测试。

## 局限与风险

- 真机仅两次成功试验，固定扣环单杠；无主动抓放、自动切换、更多独立场景或跨本体验证。
- 并联肘奇异与仿真/真机动力学差异未彻底解决，作者计划机械限位、执行器系统辨识、接触感知和自动切换。
- 无公开策略权重和任务源码；论文主文从正式 HTML 通读，PDF/XML 与附件未获得，不能确认实际 actor 输入索引和归一化。

## 关联页面

- [强化学习](../methods/reinforcement-learning.md)：先探索后物理奖励塑形。
- [分层强化学习](../methods/hierarchical-reinforcement-learning.md)：阶段专家切换，此项目没有学习到的上层选择器。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：接触建模、时延、硬件奇异和验证。

## 推荐继续阅读

- [原始开源 MEVITA 双足论文](https://arxiv.org/abs/2508.17684)（基础硬件，不是本任务论文）。
- [PPO](https://arxiv.org/abs/1707.06347)（策略优化）。

## 参考来源

- [出版社论文与图表归档](../../sources/papers/iwata_giant_swing_adrr_202600008.md)
- [官方项目页、视频与基础代码边界](../../sources/sites/giant-swing-dual-arm-robot.md)
