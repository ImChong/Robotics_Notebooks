---
type: entity
project_id: linkerhand-simulation
code: https://github.com/linkerbotai/linker_hand_sim
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-15
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/linkerhand-sim.md
summary: "LinkerHand 官方仿真示例归档覆盖 Isaac Gym、MuJoCo 与 PyBullet，含手型资产、ROS 消息映射与可视化；迁移地址当前不可克隆。"
institutions:
  - linkerbot
original:
  - ../../sources/repos/linkerhand-sim.md
---

# linkerhand-sim

## 一句话定义

**linkerhand-sim** 是灵心巧手发布的灵巧手仿真示例集合，覆盖手型/左右侧资产、控制消息映射与物理步进。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第三层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 灵心巧手 |
| 类别 | 移动操作 |
| 可固定版本 | 原厂归档 `linkerbotai/linker_hand_sim@b21e9fa` |
| 入口 | Isaac Gym 独立控件、MuJoCo/ROS 1 与 ROS 2、PyBullet/ROS 1 与 ROS 2 |

### 项目流程图

```mermaid
flowchart LR
  cfg["选择手型与左右侧"] --> asset["加载对应 URDF 或 MuJoCo XML"]
  cmd["JointState 或独立控件输入"] --> map["按手型映射关节目标"]
  asset --> sim["仿真步进与可视化"]
  map --> sim
```

## 工程实践

先对齐手型、左右侧、应用的仿真器和 ROS 版本。ROS 1 MuJoCo 在 `/cb_<hand_type>_hand_control_cmd` 收消息，ROS 2 路径单独看其 README 和 launch。结对确认控制字段、关节方向和模型资产后再接上层策略。

## 局限与风险

官方旧仓已归档，README 所指迁移地址目前无法克隆。下面的调用链以可检出的官方归档为准。静态核对未运行仿真器；这些示例验证仿真接口，真机控制由各自 SDK 承担。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [Manipulation](../tasks/manipulation.md)：对照相关方法与适用场景。
- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：对照相关方法与适用场景。

## 源码运行时序图

入口：`roslaunch linker_hand_mujoco_ros linker_hand_mujoco.launch hand_type:=left hand_joint:=L10`（ROS Noetic，对应 `linker_hand_mujoco_ros/scripts/linker_hand.py`；README 另列 Isaac Gym、PyBullet、ROS 2 Jazzy 等变体，本图未画）。节点只订阅 `/cb_<hand_type>_hand_control_cmd`（`sensor_msgs/JointState`），发布者不在本仓库内。`__main__` 中的 `ControlWindow` 滑块 GUI 被注释，未启动。

```mermaid
sequenceDiagram
    participant EXT as 外部发布者 (不在本仓库, 如 rostopic pub)
    participant ROS as rospy 订阅 (topic_cmd)
    participant HC as linker_hand.py: hand_cb
    participant CV as 全局 ctrl_values
    participant MT as linker_hand.py: mujoco_thread
    participant MJ as MuJoCo (model / data / viewer)

    Note over MT,MJ: __main__ 模块级代码先加载模型
    MJ->>MJ: MjModel.from_xml_path(urdf/L10/.../linker_hand_l10_left.xml), MjData, mj_forward
    Note over MT: threading.Thread(mujoco_thread).start()
    MT->>MJ: mujoco.viewer.launch_passive(model, data)
    ROS->>ROS: topic_cmd(): rospy.Subscriber(/cb_left_hand_control_cmd, JointState, hand_cb)
    loop 每条 JointState 消息
        EXT->>ROS: JointState.position (0 到 255)
        ROS->>HC: hand_cb(data)
        HC->>HC: 按 joint_map 取位, 部分关节用 255 减 p 取反 (L10 中非 0/2/3/4/5 号, L20/L21 全部), map_range_to_joint 映射到 joint_arc
        HC->>CV: ctrl_values[map_idx] = 关节角
    end
    loop 每 10 ms, while viewer.is_running()
        MT->>CV: 读取 ctrl_values
        MT->>MJ: data.ctrl[:] = ctrl_values
        MT->>MJ: mj_step(model, data)
        MT->>MJ: viewer.sync()
    end
```

图依据：linkerbotai/linker_hand_sim@b21e9fa，`README.md`、`linker_hand_mujoco_ros/README_CN.md`、`linker_hand_mujoco_ros/launch/linker_hand_mujoco.launch`、`linker_hand_mujoco_ros/scripts/linker_hand.py`、`linker_hand_mujoco_ros/scripts/utils/mapping.py`（静态核对 L10 原生入口；其他模型映射按自身标定检查）。

## 参考来源

- [linkerhand-sim 源码归档](../../sources/repos/linkerhand-sim.md)（含迁移记录及可访问的原厂归档）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [灵心巧手 官方组织](https://github.com/linker-bot)
