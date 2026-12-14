---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-15
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/jaka_lumi.md
summary: "节卡机器人 开源项目 JAKA_Lumi（具身Agent/规划）：公开JAKA Lumi机器人平台相关开发内容，用于机械臂、移动平台与感知任务的系统集成。…"
institutions:
  - jaka
original:
  - ../../sources/repos/jaka_lumi.md
---

# JAKA_Lumi

## 一句话定义

**JAKA_Lumi** 是 [节卡机器人](https://github.com/JAKARobotics) 公开的 **具身Agent/规划** 开源项目：公开JAKA Lumi机器人平台相关开发内容，用于机械臂、移动平台与感知任务的系统集成。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 节卡机器人 |
| 类别 | 具身Agent/规划 |
| 官方组织 | https://github.com/JAKARobotics |

## 流程总览

```mermaid
flowchart LR
    RViz["MoveIt 2 与 RViz"] --> Body["躯体 FollowJointTrajectory"]
    RViz --> Arm["minicobo FollowJointTrajectory"]
    Body --> Robot["Lumi 躯体与机械臂"]
    Arm --> Robot
    Robot --> State["关节状态反馈"]
    State --> RViz
```

## 工程实践

当前 [ROS 2 工作区](https://github.com/JAKARobotics/JAKA_Lumi/blob/5fc4037c37c42bea99d7b84a082a562b3e5cd0fe/jaka_lumi_ros2/README.md) 使用 Humble 与 MoveIt 2。按实际目录 jaka_lumi_ros2 构建。真机全身控制先启 body server，再启 minicobo arm server 和 MoveIt demo，机械臂 TF 根接在躯体 link-2。也可先使用 README 的 RViz 仿真分支核对关节组。

## 局限与风险

公开仓库提供 ROS 2 驱动、模型和仿真入口。5fc4037 中的 body server 只执行收到的轨迹末点。对时序或中间路点有要求的任务，需要分别核对两个 action server。下文的视觉抓取示例属于旧提交。

## 源码运行时序图

### 当前 ROS 2 工作区

```mermaid
sequenceDiagram
    participant M as jaka_lumi_moveit_config/demo.launch.py
    participant B as lumi_body_server
    participant A as lumi_minicobo_arm_server
    participant R as RViz 与状态订阅器
    M->>B: 向躯体 action server 提交 FollowJointTrajectory
    B->>B: 取躯体目标轨迹的最后一个点
    M->>A: 向机械臂 action server 提交 FollowJointTrajectory
    B-->>R: 发布躯体关节状态
    A-->>R: 发布机械臂关节状态
```

图依据为 5fc4037 的两个 action server，按上游 README 的真机配置。Isaac Sim 分支使用单独的状态和命令话题。

### 旧提交的视觉抓取示例

本仓库是 Demo 与资料合集，可运行代码集中在 `JAKA_Lumi_Demo_Case/compose/`（视觉抓取）、`LUMI_DEMO_BMW/`（智能体售货）和 `JAKA_Lumi_Demo_Case/{agv,body_head}/` 的小脚本。下图只画读过的视觉检测与抓取放置主流程；`LUMI_DEMO_BMW` 的 `LumiAgent/api.py`、`executer.py` 与 `video_analyser` 未读，`multi_station_demo.py`（仅 AGV 移动与站点初始位，未调用检测）也不在图中。

入口：`python visualDetect_ali.py --auto`（可加 `--camera-sn <序列号>`；工作目录需为 `compose/`，脚本用相对路径读取 `./conf/userCmdControl.json`）

```mermaid
sequenceDiagram
    participant U as 用户 visualDetect_ali.py __main__
    participant RD as run_detection()
    participant J as utilfs/jaka.py JAKA（JAKA SDK）
    participant CAM as OrbbecSDK.orbbecCamera.Camera
    participant T as utilfs/tools.py vl_ali / pixel_to_world
    participant Q as DashScope MultiModalConversation（qwen-vl-max-2025-01-25）

    U->>RD: run_detection(auto_execute, camera_serial_number)
    RD->>RD: loadJsonFile(conf/userCmdControl.json、conf/CalibParams-lumi-hand.json)
    RD->>J: JAKA(robotIP, connect=True)，_login()
    RD->>J: joint_move(basePose)，grab_action(0) 张开夹爪
    loop detect_continue
        RD->>CAM: Camera(serial_number).getColorDepthData()
        CAM-->>RD: color_img, depth_data
        RD->>T: saveOriginImg，vl_ali(tags, img_path)
        T->>Q: 图片 + 提示词（请把 X 和 Y 在图中框取出来）
        Q-->>T: JSON（label、bbox_2d）
        T-->>RD: obj_labels, obj_locs
        RD->>RD: 按 label 分出待抓物体与放置目标，取 bbox 中心像素
        RD->>T: pixel_to_world(中心像素, 深度, 相机内参, R, T)
        RD->>J: getjoints()，get_tcp_pos()
        RD->>J: kine_caculate 内调用 kine_inverse 判断抓取/放置点可达
        alt 按 operationMode 判定可达
            RD->>J: jointMove：joint_move 到抬升位，再到目标位，grab_action(1) 闭合
            RD->>J: jointMove：移到放置位，grab_action(0) 张开
            RD->>J: joint_move 回 base_loc，退出检测循环
        else 不可达或未检测到
            RD->>RD: show_unreachable_warning 或重新拍照检测
        end
    end
```

图依据：JAKARobotics/JAKA_Lumi@2b3f730，读过 README.md、JAKA_Lumi_Demo_Case/README.md、JAKA_Lumi_Demo_Case/compose/{README.md、visualDetect_ali.py、multi_station_demo.py}、compose/utilfs/tools.py（vl_ali、simple_multimodal_conversation_call、pixel_to_world）、compose/utilfs/jaka.py（类定义与 grab_action）、LUMI_DEMO_BMW/README.md 与目录列表。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人智能体执行框架](../methods/robot-agent-harness.md)：对照规划、执行接口与反馈机制。
- [机器人操作](../tasks/manipulation.md)：了解物体抓取与操作任务。

## 参考来源

- [JAKA_Lumi 源码归档](../../sources/repos/jaka_lumi.md)（<https://github.com/JAKARobotics/JAKA_Lumi>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：JAKARobotics/JAKA_Lumi@2b3f730，读过 README.md、JAKA_Lumi_Demo_Case/README.md、compose/{README.md,visualDetect_ali.py,multi_station_demo.py}、compose/utilfs/{tools,jaka}.py（部分）、LUMI_DEMO_BMW/README.md；LumiAgent 与 video_analyser 代码未读；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [节卡机器人 官方组织](https://github.com/JAKARobotics)
