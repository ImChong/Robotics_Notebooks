---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-534.md
sources:
  - ../../sources/repos/rank500-20261212-534.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/openpi-agilex.md
summary: "松灵机器人 开源项目 openpi-agilex（VLA/操作模型）：VLA/策略接入：模型输出动作块驱动本体执行…"
institutions:
  - agilex
---

# openpi-agilex

## 一句话定义

**openpi-agilex** 是 [松灵机器人](https://github.com/agilexrobotics) 公开的 **VLA/操作模型** 开源项目：VLA/策略接入：模型输出动作块驱动本体执行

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
| 机构 | 松灵机器人 |
| 类别 | VLA/操作模型 |
| 官方组织 | https://github.com/agilexrobotics |

## 原文边界核对

官方文档在 Ubuntu 22.04 给出基础权重、LeRobot 数据转换和微调配置，未声明支持其他 OS。

平台适配不等于 Hugging Face 或 OpenPI 全部数据与权重都可无改动运行。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `openpi-agilex` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [视觉–语言–动作模型](../methods/vla.md) — 延伸阅读，理解视觉与语言条件化策略。
- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

## 源码运行时序图

入口：服务端 `uv run scripts/serve_policy.py policy:checkpoint --policy.config=<config> --policy.dir=<checkpoint>`；机器人端 `python scripts/pika_inference-ros2.py`（另有 `aloha_inference-joint-ros2.py` 等同构脚本）。

```mermaid
sequenceDiagram
    autonumber
    participant Op as 操作者
    participant Srv as scripts/serve_policy.py（main）
    participant Cfg as policy_config.create_trained_policy
    participant WS as websocket_policy_server.WebsocketPolicyServer
    participant Pol as policy.Policy（infer）
    participant Cli as scripts/pika_inference-ros2.py（RosOperator）
    participant CP as openpi_client.WebsocketClientPolicy
    participant Ros as ROS2 话题（相机 / 关节 / 位姿）
    Op->>Srv: 启动策略服务
    Srv->>Cfg: create_trained_policy(config, checkpoint_dir)
    Cfg-->>Srv: Policy（模型 + 输入/输出 transforms + norm_stats）
    Srv->>WS: WebsocketPolicyServer(policy, port, metadata, rtc_config)
    Srv->>WS: serve_forever（asyncio.run 监听 0.0.0.0:port）
    Op->>Cli: 启动机器人推理脚本
    Cli->>Cli: main：rclpy.init，RosOperator(args)，rclpy.spin
    Cli->>Ros: __init__ 创建订阅者与控制发布者
    Cli->>Cli: __init__ 启动 model_inference 线程
    Cli->>CP: make_policy → WebsocketClientPolicy(host, port)
    CP->>WS: ws 连接（_wait_for_server）
    WS-->>CP: 首包 msgpack metadata
    loop model_inference 线程内循环
        Ros-->>Cli: 回调写入帧缓存（get_frame / check_frame）
        Cli->>Cli: inference_process(args, t, ros_operator, policy)
        Cli->>CP: policy.infer(observation)
        CP->>WS: msgpack 观测（可含 prev_action_chunk，RTC 时）
        WS->>Pol: infer(obs)
        Pol-->>WS: actions（已反归一化）
        WS-->>CP: msgpack action + server_timing
        CP-->>Cli: action_pred['actions']
        Cli->>Ros: arm_joint_state_ctrl / arm_end_pose_ctrl 发布控制话题
    end
```

图依据：agilexrobotics/openpi-agilex@432577c，读过 `README.md`、`scripts/serve_policy.py`、`src/openpi/policies/policy_config.py`、`src/openpi/policies/policy.py`、`src/openpi/serving/websocket_policy_server.py`、`packages/openpi-client/src/openpi_client/websocket_client_policy.py`、`scripts/pika_inference-ros2.py`（未运行）。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-534.md)

- [openpi-agilex 源码归档](../../sources/repos/openpi-agilex.md)（<https://github.com/agilexrobotics/openpi-agilex>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-11-02）：agilexrobotics/openpi-agilex@432577c，读过 `README.md`、`scripts/serve_policy.py`、`src/openpi/policies/policy_config.py`、`src/openpi/policies/policy.py`、`src/openpi/serving/websocket_policy_server.py`、`packages/openpi-client/src/openpi_client/websocket_client_policy.py`、`scripts/pika_inference-ros2.py`；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [松灵机器人 官方组织](https://github.com/agilexrobotics)
