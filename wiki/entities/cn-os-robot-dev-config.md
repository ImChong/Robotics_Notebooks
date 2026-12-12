---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
original: ../../sources/repos/rank500-20261212-548.md
sources:
  - ../../sources/repos/rank500-20261212-548.md
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/robot_dev_config.md
summary: "地瓜机器人 开源项目 robot_dev_config（工程与工具）：作为TogetheROS.Bot开发入口组织机器人中间件、依赖和设备配置。…"
institutions:
  - d-robotics
---

# robot_dev_config

## 一句话定义

**robot_dev_config** 是 [地瓜机器人](https://github.com/D-Robotics) 公开的 **工程与工具** 开源项目：作为TogetheROS.Bot开发入口组织机器人中间件、依赖和设备配置。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第四层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 地瓜机器人 |
| 类别 | 工程与工具 |
| 官方组织 | https://github.com/D-Robotics |

## 原文边界核对

目录用 vcs 描述依赖项目，Ubuntu 20.04 Docker 是交叉编译文档的环境边界。

配置仓提供依赖装配而非所有源码镜像，也不是另一发行版的兼容声明。

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `robot_dev_config` 仓库并核对 README 许可与依赖。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- 本轮按固定提交核对公开资料；不将文档示例视为独立复现。

## 源码运行时序图

入口：`bash robot_dev_config/build.sh -p X3`（在交叉编译 docker 内、`cc_ws/tros_ws` 目录下执行；本仓库只含构建脚本，不含机器人运行时代码，图为构建调用链）。

```mermaid
sequenceDiagram
    participant U as 开发者 tros_ws
    participant B as build.sh
    participant CL as clear_COLCON_IGNORE.sh
    participant AB as all_build.sh X3 分支
    participant CB as colcon build
    participant I as install 目录

    U->>B: bash robot_dev_config/build.sh -p X3 可选 -s 包名 -g ON
    B->>B: getopt 解析 platform selection build_testing
    B->>CL: 清除 src 下的 COLCON_IGNORE
    Note over B: build_testing 为 ON 时删除 performance_test_fixture 的 COLCON_IGNORE
    B->>B: sysroot_docker/usr 软链到 usr_x3 并 export ROS_VERSION 与平台变量
    B->>B: export TARGET_ARCH 与 CROSS_COMPILE 并 source /opt/ros/humble/setup.bash
    B->>AB: 调用 all_build.sh 触碰一批 COLCON_IGNORE 排除不编译的包
    B->>B: 默认分支再触碰 hobot_audio hobot_slam performance_test 的 COLCON_IGNORE
    B->>CB: colcon build PACKAGE_SELECTION --merge-install 工具链 aarch64_toolchainfile.cmake -DPLATFORM_X3=ON -DTHIRDPARTY=ON
    CB-->>I: 生成 install 目录
    Note over B,CB: hobot_audio、orb_slam3、performance_test 走专用分支，要求先有全量 install
```

图依据：robot_dev_config@3255419，读过 README.md、build.sh（全文）、all_build.sh（前后段）、clear_COLCON_IGNORE.sh；`minimal_build.sh` 等其它平台脚本未画入图。未运行脚本。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人软件系统集成](../methods/robot-software-integration.md)：对照相关方法与适用场景。
- [机器人控制系统架构](../methods/robot-control-architecture.md)：对照相关方法与适用场景。

## 参考来源

- [固定一手资料核对](../../sources/repos/rank500-20261212-548.md)

- [robot_dev_config 源码归档](../../sources/repos/robot_dev_config.md)（<https://github.com/D-Robotics/robot_dev_config>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

- 源码核对（2026-11-02）：D-Robotics/robot_dev_config@3255419，读过 README.md、build.sh、all_build.sh、clear_COLCON_IGNORE.sh；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [地瓜机器人 官方组织](https://github.com/D-Robotics)
