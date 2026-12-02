---
type: entity
project_id: robocon-legged-map
code: https://github.com/Lain-Ego0/ROBOCON-Legged-Map
status: complete
updated: 2026-12-02
tags: [quadruped, loco-manipulation, simulation, slam, mujoco, robocon]
summary: "ROBOCON-Legged-Map 是 Lain-Ego0 的 ROBOCON 2027 赛场仿真器，串联 S-Dog 四足策略、双吸盘臂、CPU GLIM 定位与浏览器遥测。"
original:
  - ../../sources/repos/robocon-legged-map.md
sources:
  - ../../sources/repos/robocon-legged-map.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/robot-state-estimation-workflow.md
  - ../tasks/loco-manipulation.md
  - ./mujoco-wasm.md
  - ./paper-supermimic.md
---

# ROBOCON-Legged-Map：四足搬运与定位仿真 | ROBOCON 2027 Legged Robot Simulator

## 一句话定义

把赛场、四足低层速度跟踪、双臂取放、箱体感知和 CPU 激光惯性定位组合成一个可读源码的 MuJoCo 任务仿真器。它是参赛项目，不是赛事官方仿真或比赛成绩。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| IMU | Inertial Measurement Unit | 仿真产生的惯性观测 |
| GICP | Generalized Iterative Closest Point | GLIM CPU 后端的点云配准方法 |
| IPC | Inter-Process Communication | 在 Python 与原生定位进程间传递数据 |
| ONNX | Open Neural Network Exchange | 仓库携带的 S-Dog 运动策略文件格式 |
| WASM | WebAssembly | 浏览器端执行 MuJoCo 运动学的方式 |

## 为什么重要

这个例子可以拆开观察“有哪些箱可以搬”“如何走到位”“吸盘能否贴上”以及“定位坏了怎么办”。后端与浏览器解耦：后端负责仿真、感知、规划，网页消费约 0.5 kB 位姿快照并重算运动学，不传连续仿真视频；仪表盘的深度图端点是另一路数据。

## 核心机制

- 50 Hz 控制周期包含 10 个 2 ms MuJoCo 子步。S-Dog SuperMimic 策略输入 47 维观测的 5 帧历史，执行速度跟踪；机械臂为两条 4 自由度链，使用逆解和位置执行器。
- 10 Hz 旋转激光模型与 500 Hz IMU 通过有界 IPC 接入 CPU GLIM。任务赛和障碍赛只接受通过检查的 GLIM 位姿；超过 0.75 个仿真秒、估计无效或守卫拒绝时，下发零速度命令。2D 定位留作诊断，不充当自主控制的回退。
- 深度射线与仿真实例信息进入 `PerceptionWorld`；任务状态机做选箱、规划、贴近、对准、取放和归位。吸盘覆盖箱顶才允许刚性 weld，运送中箱体仍与周围环境做碰撞检测。
- 模式包括任务赛、障碍赛及键盘手动。仓库主控流程无需 CUDA 或 ROS；CPU 后端不等于浏览器禁用图形硬件加速，也不保证所有硬件都达实时。

```mermaid
flowchart LR
    A["MuJoCo 赛场与机器人"] --> B["深度射线与箱体关联"]
    A --> C["激光扫描与 IMU"]
    C --> D["独立 CPU GLIM"]
    D --> E["位姿年龄与跳变检查"]
    E --> F["任务状态机与 A 星规划"]
    B --> F
    F --> G["S-Dog 速度控制与机械臂逆解"]
    G --> A
    A --> H["位姿快照与网页诊断"]
```

### 运行时序（对应源码）

```mermaid
sequenceDiagram
    participant App as sim.app
    participant Mission as sim.mission
    participant Robot as sim.robot 和 MuJoCo
    participant SLAM as sim.glim_bridge 和原生 GLIM
    participant Web as sim/web/viewer.js
    loop 每个控制周期
        App->>App: 按感知时钟更新箱体，检查上一批 GLIM 结果
        alt 自主模式且位姿有效
            App->>Mission: 使用场地位姿和感知箱心推进任务
            Mission-->>App: 速度命令和取放目标
        else 自主定位无效
            App->>App: 使用零速度命令
        end
        App->>Robot: 推进机械臂与 infer_step
        Robot-->>SLAM: 子步回调提供 IMU 与扫描
        SLAM-->>App: 异步位姿，按 generation 过滤后对齐场地
        App->>App: 发布新的 qpos 快照
    end
    Web->>App: GET /scene.mjb 及轮询 /api/pose
    App-->>Web: 编译模型与二进制位姿
    Web->>Web: mj_kinematics 后由 Three.js 绘制
```

## 实验与复现证据

维护者的[复现报告](https://github.com/Lain-Ego0/ROBOCON-Legged-Map/blob/e1a933caac17ea727a32f28598ccdcb4f2eec265/sim/docs/reproduction.md)区分了两组结果：

| 设置 | 作者报告 | 不能据此推断 |
|---|---|---|
| 紧凑机械臂、相机箱体感知，注入底盘真值 | 8 件物资，4 件独立归位、4 件叠放，1800/1900，约 146.8 秒 | 不是 CPU GLIM 全链成绩 |
| 此前长臂版，使用 CPU GLIM 定位链 | 8/8，1750/1900，173.6 秒 | 不是当前紧凑臂配置的同设定结果 |

上述是作者仿真记录，不是本次复跑，也不是实物赛场成绩。

## 与其他工作对比

[SuperMimic](./paper-supermimic.md)讨论如何训练人形全身跟踪；这里使用已有 S-Dog 速度策略和显式任务规划，重点在系统集成，不是新的策略学习算法。[MuJoCo WASM](./mujoco-wasm.md)可在浏览器执行仿真和运动学，本项目把物理留在 Python 服务端，WASM 仅消费后端位姿来绘制。

## 工程实践

按源码说明先装 Python 环境确认场地与仪表盘，再装 CPU GLIM 验证自主模式。分别跑 `scripts/check_sim.py` 检查吸盘覆盖、抓取与收臂，跑传感器回放检查定位桥，最后跑自主任务并记录位姿年龄、停驶原因、归位与叠放计分。不要把注入真值的回归录像当全链定位验收；若评估能否实时，单独记录仿真时间与墙钟时间之比。

## 局限与风险

箱体感知使用仿真实例信息和已确认货位，吸附用刚性约束，位姿守卫与桥接的行为也未经实机证实。仓库公开可读，但只查到 README 的参赛队使用说明，不能推定可自由商用或再授权。

## 结论

项目最值得借鉴的是分开检查动作执行、感知和定位，并明确区分使用仿真真值的回归与真实估计链运行。8 箱双层叠放要连同机械臂版本和定位设置一起解读。

## 关联页面

- [机器人导航工作流](../methods/robot-navigation-workflow.md)：位姿守卫、路径跟踪与卡死重规划的实际组合。
- [移动操作](../tasks/loco-manipulation.md)：底盘站位与机械臂可达空间共同决定取放。

## 参考来源

- [维护者仓库、中文 README 与赛场模型](https://github.com/Lain-Ego0/ROBOCON-Legged-Map)
- [维护者复现文档](https://github.com/Lain-Ego0/ROBOCON-Legged-Map/blob/e1a933caac17ea727a32f28598ccdcb4f2eec265/sim/docs/reproduction.md)
- [CPU GLIM 集成说明](https://github.com/Lain-Ego0/ROBOCON-Legged-Map/blob/e1a933caac17ea727a32f28598ccdcb4f2eec265/slam3d/README.md)
- [来源归档](../../sources/repos/robocon-legged-map.md)

## 推荐继续阅读

- [机器人导航工作流](../methods/robot-navigation-workflow.md)和[状态估计工作流](../methods/robot-state-estimation-workflow.md)：区分地图重定位、位姿质量门槛和控制安全状态。
- [移动操作](../tasks/loco-manipulation.md)与 [MuJoCo WASM](./mujoco-wasm.md)：分别检查取放闭环和网页回放。
