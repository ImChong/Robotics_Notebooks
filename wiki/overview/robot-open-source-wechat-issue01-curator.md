---
type: overview
tags: [open-source, hardware, humanoid, mobile-robot, manipulator, wechat-curator]
status: complete
updated: 2026-12-22
related:
  - ./robot-open-source-wechat-issue02-curator.md
  - ../entities/open-source-humanoid-hardware.md
  - ../entities/humanoid-robot.md
  - ../entities/quadruped-robot.md
  - ../entities/fourier-grx-n1.md
  - ../entities/agibot-lingxi-x1.md
  - ../entities/tienkung-humanoid-open-source.md
  - ../entities/x-humanoid.md
  - ../entities/odri-solo-and-bolt.md
  - ../entities/berkeley-humanoid-lite.md
  - ../entities/orca-hand.md
  - ../entities/turtlebot3.md
  - ../entities/robotis-open-manipulator-line.md
  - ../entities/robotis-op3.md
  - ../entities/robotis-thormang3.md
  - ../queries/humanoid-hardware-selection.md
original:
  - ../../sources/repos/fourier-n1-core-docs-reading-2026-11-15.md
  - ../../sources/sites/agibot-lingxi-x1-docs.md
  - ../../sources/repos/deploy-tienkung.md
  - ../../sources/sites/x-humanoid.md
  - ../../sources/papers/open_torque_controlled_modular_robot_solo_arxiv_1910_00093.md
  - ../../sources/repos/berkeley_humanoid_lite.md
  - ../../sources/papers/orcahand_reading_arxiv_2504_04259.md
  - ../../sources/repos/turtlebot3-robotis.md
  - ../../sources/repos/open_manipulator_robotis.md
  - ../../sources/repos/robotis-op3.md
  - ../../sources/papers/health-next200-146-robotis-thormang3.md
sources:
  - ../../sources/repos/fourier-n1-core-docs-reading-2026-11-15.md
  - ../../sources/sites/agibot-lingxi-x1-docs.md
  - ../../sources/repos/deploy-tienkung.md
  - ../../sources/sites/x-humanoid.md
  - ../../sources/papers/open_torque_controlled_modular_robot_solo_arxiv_1910_00093.md
  - ../../sources/repos/berkeley_humanoid_lite.md
  - ../../sources/papers/orcahand_reading_arxiv_2504_04259.md
  - ../../sources/repos/turtlebot3-robotis.md
  - ../../sources/repos/open_manipulator_robotis.md
  - ../../sources/repos/robotis-op3.md
  - ../../sources/papers/health-next200-146-robotis-thormang3.md
  - ../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md
summary: "按复现任务整理 10 组平台的官方入口，区分硬件发布、训练环境、部署代码和产品文档。"
---

# 机器人开源宝库（微信策展第01期）— 索引

## 一句话定义

本页把第三方微信清单中的 **10 个开源机器人/平台**拆成独立实体节点，并在此集中列出**官方文档与组织级 GitHub**入口，避免把网盘短链当作唯一分发源。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 结构设计和制造文件 |
| URDF | Unified Robot Description Format | 描述机器人连杆与关节 |
| BOM | Bill of Materials | 物料清单，硬件零部件列表 |

## 为什么重要

- **入口分散**：同一品牌下常有「文档站 / 组织 GitHub / 教育 eManual / 网盘物料」多条路径，初学者易漏。
- **与硬件选型页衔接**：可与 [开源人形硬件方案对比](../entities/open-source-humanoid-hardware.md)、[人形机器人](../entities/humanoid-robot.md) 对照阅读。

## 01–10 实体页一览

| # | 实体页 | 一句话 |
|---|--------|--------|
| 01 | [傅利叶 GRX N1](../entities/fourier-grx-n1.md) | 傅利叶开源人形线 N1：官方文档站 + FFTAI 组织仓 · [依据](../../sources/repos/fourier-n1-core-docs-reading-2026-11-15.md) |
| 02 | [智元灵犀 X1（Agibot）](../entities/agibot-lingxi-x1.md) | 智元 Agibot 灵犀 X1：文档中心 + AgibotTech 组织仓 · [依据](../../sources/sites/agibot-lingxi-x1-docs.md) |
| 03 | [天工 Lite / Pro](../entities/tienkung-humanoid-open-source.md) | 北京人形创新中心天工部署示例与开放资源；机构总览见 [X-Humanoid](../entities/x-humanoid.md) · [依据1](../../sources/repos/deploy-tienkung.md)、[依据2](../../sources/sites/x-humanoid.md) |
| 04 | [ODRI Solo / Bolt](../entities/odri-solo-and-bolt.md) | ODRI 扭矩控制腿足平台：架构论文 + 组织仓 · [依据](../../sources/papers/open_torque_controlled_modular_robot_solo_arxiv_1910_00093.md) |
| 05 | [Berkeley Humanoid Lite](../entities/berkeley-humanoid-lite.md) | 伯克利轻量人形，软件仓与 CAD 发布分开 · [依据](../../sources/repos/berkeley_humanoid_lite.md) |
| 06 | [Orca Hand](../entities/orca-hand.md) | 虎鲸巧手：官网硬件/固件 + GitHub · [依据](../../sources/papers/orcahand_reading_arxiv_2504_04259.md) |
| 07 | [TurtleBot3](../entities/turtlebot3.md) | ROBOTIS 教育轮式平台：eManual + turtlebot3 仓 · [依据](../../sources/repos/turtlebot3-robotis.md) |
| 08 | [ROBOTIS 机械臂/手产品线](../entities/robotis-open-manipulator-line.md) | OpenMANIPULATOR 等系列文档索引 · [依据](../../sources/repos/open_manipulator_robotis.md) |
| 09 | [ROBOTIS OP3](../entities/robotis-op3.md) | 小型人形 OP3：eManual 与资源树 · [依据](../../sources/repos/robotis-op3.md) |
| 10 | [ROBOTIS THORMANG3](../entities/robotis-thormang3.md) | 全尺寸人形 THORMANG3：eManual 与资源树 · [依据](../../sources/papers/health-next200-146-robotis-thormang3.md) |

## 工程实践与复用建议

1. **重建机体。** 以 Berkeley Humanoid Lite 为例，先配对机械版本、打印件和物料表。代码仓 README 指向文档的 Releases，代码与其他资产还分别列出 MIT 和 CC BY-SA 4.0。
2. **搭建仿真。** 检查模型描述、关节顺序和训练环境是否属于同一版本。Lite 的 `_assets` 提供模型描述，`_lowlevel` 放机载代码。
3. **复用软件。** 从 TurtleBot3 的仓库分工或 OP3 的依赖列表选择与 ROS 发行版匹配的包，记录提交号。产品手册不能证明固件和全部设计图可下载。

## 常见误区与局限
- **误区：「微信里给的网盘 = 官方唯一源」。** 网盘路径与提取码可能变更；STEP/BOM 应以 **GitHub Release 或官网下载页** 交叉验证。
- **误区：「10 个都是人形」。** 清单含 **四足、轮式、机械臂/手**；选型时请回到任务定义（locomotion / manipulation / research）。

## 核心原理：架构与路线图

```mermaid
flowchart TD
    Root["微信策展第01期 (01-10 开源入口)"] --> Hum["人形整机 (傅利叶 GRX N1 / 智元灵犀 X1 / 天工 Lite&Pro / Berkeley Humanoid Lite / ROBOTIS OP3 & THORMANG3)"]
    Root --> Leg["扭矩腿足平台 (ODRI Solo / Bolt)"]
    Root --> Wheel["教育轮式平台 (TurtleBot3)"]
    Root --> Hand["机械臂与灵巧手 (Orca Hand / ROBOTIS 机械臂产品线)"]
    Hum --> Verify["交叉验证入口: 官方文档站与组织级 GitHub Release (替代网盘短链)"]
    Leg --> Verify
    Wheel --> Verify
    Hand --> Verify
```

## 关联页面

- [开源人形硬件方案对比](../entities/open-source-humanoid-hardware.md)
- [人形机器人](../entities/humanoid-robot.md)
- [四足机器人](../entities/quadruped-robot.md)
- [Query：人形机器人硬件怎么选](../queries/humanoid-hardware-selection.md)

## 推荐继续阅读

- 原文清单（便于对照网盘口令）：[微信公众号文章](https://mp.weixin.qq.com/s/3mF9a5Iuk7-WMg4-jCfBtA)

## 参考来源

表中依据来自对应项目的官方文档、仓库或架构论文。以下早期清单只保留分组，不据此推断十项全部开放。

- [wechat_jixie_robot_open_source_treasury_issue01_10_robots.md](../../sources/blogs/wechat_jixie_robot_open_source_treasury_issue01_10_robots.md)
