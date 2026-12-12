---
type: entity
tags: [repo, china-embodied-opensource, open-source, project, qztech]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-560.md
sources:
  - ../../sources/repos/rank500-20261212-560.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/sim2real-inference_code.md
  - ../../sources/repos/cn_os_sim2real.md
summary: "高擎机电 开源项目 sim2real（仿真环境）：策略部署运行时：加载训练策略、下发关节命令…"
institutions:
  - hightorque
---

# sim2real

## 一句话定义

**sim2real** 是 [高擎机电](https://github.com/HighTorque-Robotics) 公开的 **仿真环境** 开源项目：策略部署运行时：加载训练策略、下发关节命令

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 高擎机电 |
| 类别 | 仿真环境 |
| 官方组织 | https://github.com/HighTorque-Robotics |

## 原文边界核对

官方说明将此包定位为 ROS1 上的强化学习推理演示，主流程使用状态机而非直接复用训练环境。

状态切换与策略推理配置是接口示例；不外推到硬件时延或恢复能力。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `sim2real` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 源码运行时序图

入口：`roslaunch hightorque_rl_inference hightorque_rl_inference.launch`（启动节点 `hightorque_rl_inference_node`，参数 `model_type=pi_plus`；README 的构建方式为 `catkin build`）。

```mermaid
sequenceDiagram
    participant U as 用户 / roslaunch
    participant M as src/main.cpp<br/>main()
    participant N as src/hightorque_rl_inference.cpp<br/>HighTorqueRLInference
    participant Y as config_example.yaml<br/>(yaml-cpp)
    participant MASTER as sim2real_master_node（外部）<br/>rbt_state / mtr_state
    participant IMU as /imu/data
    participant JOY as /joy、/cmd_vel
    participant RK as RKNN 运行时<br/>(rknn_api.h，*.rknn 策略)
    participant BOT as /pi_plus_all、/pi_plus_preset<br/>（外部驱动订阅）

    U->>M: roslaunch hightorque_rl_inference.launch
    M->>N: ros::init；make_shared<HighTorqueRLInference>(nh)
    N->>Y: 构造函数：YAML::LoadFile(config_file)，读取 policy_path、尺度、frame_stack 等
    M->>N: init()
    N->>BOT: advertise /{model_type}_all、/{model_type}_preset
    N->>MASTER: subscribe rbt_state、mtr_state
    N->>IMU: subscribe /imu/data
    N->>JOY: subscribe /cmd_vel、/joy
    loop 最多 50 次（100 Hz spinOnce）
        MASTER-->>N: robotStateCallback / motorStateCallback
        IMU-->>N: imuCallback（quat → quat2euler）
    end
    N->>RK: loadPolicy()：rknn_init、rknn_query（PLATFORM_ARM 下）
    M->>N: run()
    loop rlCtrlFreq 循环
        N->>N: ros::spinOnce
        alt currentState_ != NOT_READY
            N->>N: updateObservation（相位 sin/cos、cmd、关节位置/速度、角速度、欧拉角，帧堆叠）
            N->>RK: updateAction：rknn_inputs_set → rknn_run → rknn_outputs_get
            RK-->>N: action（clamp）
        end
        JOY-->>N: 手柄组合键（LT+RT+START / LT+RT+LB）
        N->>BOT: 复位：发布 /{model_type}_preset（frame_id=zero）→ STANDBY
        N->>N: 状态机 NOT_READY → STANDBY ⇄ RUNNING
        N->>BOT: 发布 JointState（22 维，前 12 维 = action × scale，其余 0）
    end
```

图依据：HighTorque-Robotics/sim2real-inference_code@28a46b1，读过 README.md、src/hightorque_rl_inference/launch/hightorque_rl_inference.launch、src/main.cpp、src/hightorque_rl_inference.cpp（init、loadPolicy、updateObservation、updateAction、quat2euler、run；构造函数仅检索 YAML 读取位置）。

## 关联页面

- [执行器建模](../methods/actuator-network.md) — 从执行器响应角度理解策略迁移时的关节命令一致性。
- [强化学习](../methods/reinforcement-learning.md) — 区分仿真训练与此项目所处的策略执行环节。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-560.md)

- [sim2real 源码归档](../../sources/repos/cn_os_sim2real.md)（<https://github.com/HighTorque-Robotics/sim2real-inference_code>）

- [sim2real 源码归档](../../sources/repos/sim2real-inference_code.md)（<https://github.com/HighTorque-Robotics/sim2real-inference_code>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：HighTorque-Robotics/sim2real-inference_code@28a46b1，读过 README.md、launch/hightorque_rl_inference.launch、src/main.cpp、src/hightorque_rl_inference.cpp（init、loadPolicy、updateObservation、updateAction、run；构造函数仅检索 YAML 读取位置）；config_example.yaml 与 rknn 模型未读；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [高擎机电 官方组织](https://github.com/HighTorque-Robotics)
