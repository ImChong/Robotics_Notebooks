---
type: entity
project_id: itwalks
project: https://abdumutalipabay0.github.io/itwalks/
code: https://github.com/abdumutalipabay0/itwalks
repository_owner: abdumutalipabay0
status: complete
updated: 2026-12-26
tags: [repo, agent-skills, quadruped, locomotion, mujoco, cma-es, simulation]
summary: "itwalks 是 MIT 开源的编码智能体技能，给小型舵机腿足机器人进行 MuJoCo 步态搜索、扰动考试及控制器/网页输出；当前只有仿真及模拟板级验证。"
original: ../../sources/repos/itwalks.md
sources:
  - ../../sources/repos/itwalks.md
related:
  - ./text2mujoco.md
  - ./sesame-robot.md
  - ./mujoco.md
  - ../methods/cma-es.md
  - ../tasks/locomotion.md
  - ../concepts/gait-generation.md
  - ../methods/sim2real-transfer-workflow.md
---

# itwalks：小型舵机机器人步态搜索与验证 Agent Skill

## 一句话定义

**你描述或设计小型舵机腿足机器人，编码智能体绘制结构，itwalks 用 MuJoCo 和 CMA-ES 找步态，再在扰动仿真中考试，生成可检查的控制与硬件原型交付物。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy | 搜索低维周期步态的进化策略 |
| IMU | Inertial Measurement Unit | 可选的姿态及角速度反馈 |
| MJCF | MuJoCo XML Format | MuJoCo 物理仿真模型 |
| URDF | Unified Robot Description Format | 可导入的机器人描述格式 |
| PWM | Pulse Width Modulation | 常见舵机命令接口 |
| STL | Standard Triangle Language | 三角网格打印文件 |

## 为什么重要

[Text2MuJoCo](./text2mujoco.md) 生成可验证仿真场景，而 itwalks 关注小型机器人能否以低成本舵机、给定结构及供电真正产生稳定步态。它将人工反复修改控制脚本的操作下沉给确定性优化、评测与程序生成工具；[Sesame Robot](./sesame-robot.md) 则是特定四足硬件和固件项目，二者用途不同。

## 核心原理

1. 智能体描述结构（robot.json、MJCF 或 URDF），为各关节填写范围、连杆质量、舵机及供电；`check` 核对形态、重量与可见碰撞问题。solid.py 辅助 CAD/打印件，但不是完整的机械制造认证。
2. 每关节目标是偏置 + 一次、二次谐波的正弦/余弦，可加六维姿态/角速度反馈。搜索可以约束镜像同步或半周期错相，也可自由优化。默认少于四足允许 IMU，双足恐龙示例可不用传感器。
3. CMA-ES 采样参数，按适应度更新均值、协方差与采样步长。train 三阶段由理想世界到多扰动世界，评分综合均值和最差候选表现、摔倒与舵机负载等。默认 10000 个 gait×world rollout（少于四足 24000），不是训练神经网络的梯度步数，也不限定墙钟时间。选择另用随机世界，最终考试与训练随机数流分开。
4. `cmd_walk` 写出控制器、评测报告与可交互/回放页面。生成板级程序取决于关节角度、引脚、舵机支持及离线回放一致性。换向能力必须单独验收。

## 流程总览

```mermaid
flowchart TD
  A["用户需求或已有机器人模型"] --> B["编码智能体生成或修改结构"]
  B --> C["check：模型及舵机检查"]
  C --> D["CMA-ES 搜索低维周期步态"]
  D --> E["逐渐加入仿真扰动"]
  E --> F["留出世界选择候选"]
  F --> G["独立 exam：100 个联合扰动世界及专项检查"]
  G --> H["报告、Python/板级程序、3D 页、视频"]
  G --> I["结构或供电不满足则修改设计"]
  I --> B
```

## 源码运行时序图

依据固定版本 `itwalks.py` 的 `cmd_walk`、`load_robot`、`practise`、`train`、`CMA.ask/tell`、`Trial.rough`、`evaluate`、`finish`、`write_sketch` 及 `controller`；时序为 CPU 仿真流程，不是实机电机执行。

```mermaid
sequenceDiagram
  autonumber
  participant A as Agent / CLI
  participant W as cmd_walk
  participant P as practise / train
  participant C as CMA
  participant T as Trial / Sim
  participant E as evaluate / finish
  A->>W: 模型与舵机、供电参数
  W->>W: load_robot / 检查质量与供电
  W->>P: 搜索参数
  loop 多阶段候选评估
    P->>C: ask
    C-->>P: 候选参数
    P->>T: expand 并运行候选轨迹
    T-->>P: 运动与载荷指标
    P->>C: tell 更新搜索分布
  end
  P->>E: 候选选择后独立考试
  E-->>W: verdict、gait、result
  W-->>A: 控制器、报告、页面及输出文件
```

## 工程实践

**软件：** MIT 许可；Python 3.11+，代码要求 MuJoCo 4 或更新版，NumPy、Pillow；项目称 CPU 即可运行，不需 GPU/ROS。控制周期 20 ms（50 Hz），普通仿真步 5 ms（200 Hz，decimation=4），精细仿真步 1 ms 是额外检查。注意是真实控制环的时序目标，不是已测实机频率。

**考试规则：** 100 个10秒联合扰动场景（摩擦、质量、舵机强度、延迟、齿隙、噪声、推扰），走动与不摔倒才计入通过；另测试站立、停止再启动、6 mm 起伏、热代理及载荷。热负载超过36%标问题，超过50%判失败，计算依据 RMS 扭矩占标称堵转扭矩而非温度传感器。弱舵机45–60%另测40个世界且不直接改变 verdict。

### 评测与对比

| 作者报告（仿真，七个新设计的例子） | 平地联合扰动 | 6 mm 起伏 | 弱舵机 | 结论 |
|---|---:|---:|---:|---|
| 猫，8 MG90S | 100/100 | 40/40 | 24/40 | WALKS，不能转弯 |
| 双足恐龙，4 MG90S | 100/100 | 34/40 | 35/40 | WALKS, WITH PROBLEMS（起伏低于36/40） |
| 狗，12 MG90S | 99/100 | 37/40 | 22/40 | WALKS，但另外10个种子中5次判有问题 |
| 六足可乐机器人，12 MG996R | 100/100 | 40/40 | 40/40 | WALKS，非实物承载认证 |

旧版24个设计对照，带技能23/24、Claude alone 21/24（p=0.63），平均35/28分钟；并不能证明技能提高设计成功率或省时。独立约定的32个机器人步态复测双方30/32（各有2例独有成功），并不证明通用最优。作者另公开0.1版对14个别人已经制造的机器人的判断仅8/14正确；0.2版该测试尚未完成。七个图库机器人未实体制造；0.1历史结果 JSON 的24条试验不能与0.2混用。

**交付：** robot.xml、gait.json、controller.py、result.json、report.md、parts.md、3D 网页、视频；支持时生成 Arduino/ESP32/Pico 程序，智能体另外生成打印文件和 BOM。源码实际模拟检查 .ino 与 Python 角度是否一致；固件从未烧到真实板卡，不应理解为已上机。

## 局限与风险

- **仿真通过不等于真机通过。** README 和项目官网明确没有实体样机，控制板代码只在主机模拟舵机编译运行；塑料形变、电缆牵引、装配误差和实际电源瞬态未充分建模。
- 固定考试的一百个世界可能被多次设计间接过拟合；报告了不同种子但不是实测概率。热模型假设及舵机标称/实测来源不一致，不能承诺持续安全负载。
- 目标是小型舵机腿足平台；不适用于轮式、机械臂、无人机或全尺寸人形。并非让 G1 直接运行此步态，也不是硬件可制造性保证。

## 关联页面

- [Text2MuJoCo](./text2mujoco.md)：自然语言到可验证 MJCF 场景
- [Sesame Robot](./sesame-robot.md)：已有创客四足硬件与固件
- [MuJoCo](./mujoco.md) / [CMA-ES](../methods/cma-es.md)
- [移动运控](../tasks/locomotion.md) / [步态生成](../concepts/gait-generation.md)
- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [一手原文与固定版本归档](../../sources/repos/itwalks.md)
- [作者建议及入库范围 Issue #5151](https://github.com/ImChong/Robotics_Notebooks/issues/5151)
- [官方评测记录](https://github.com/abdumutalipabay0/itwalks/tree/59c70932b50e37ac60661b2d54231dcc36ed3adb/validation)

## 推荐继续阅读

- [官方项目主页及七个仿真机器人](https://abdumutalipabay0.github.io/itwalks/)
- [考试协议与修改记录](https://github.com/abdumutalipabay0/itwalks/blob/59c70932b50e37ac60661b2d54231dcc36ed3adb/validation/EXAM.md)
