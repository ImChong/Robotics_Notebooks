---
type: entity
tags: [repo, china-embodied-opensource, project]
status: complete
updated: 2026-12-12
related:
  - ../methods/robotic-manipulation-systems.md
  - ../tasks/manipulation.md
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/roh_demos.md
summary: "roh_demos 按手套、手势、gForce 和手部循环操作组织 ROHand 示例入口。"
institutions:
  - ohand
original:
  - ../../sources/repos/roh_demos.md
---

# 傲意灵巧手示例集：roh_demos

## 一句话定义

roh_demos 按手套、手势、gForce 和手部循环操作组织 ROHand 示例入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 给外部程序提供的调用接口 |
| ROS | Robot Operating System | 常见机器人中间件；不假设本项目必然依赖 |
| SDK | Software Development Kit | 设备接口与示例 |

## 为什么重要

仓库收录多种演示不是一套统一设备 API；识别脚本会不会主动驱动硬件比有无示例重要。

## 核心原理

根 README 指向分类演示；loop_test 的 Application 用 Modbus 读写例程，并按有载和无载执行不同循环，而不是一份反馈精度测量报告。

## 源码运行时序图

以下为[固定提交](https://github.com/oymotion/roh_demos/tree/ca7d67fe30cd3d9ec002f973c10cea461d02e326)中相关示例或公开接口的静态调用关系。

```mermaid
sequenceDiagram
    participant A as 本地循环示例
    participant B as Application
    participant C as Modbus 客户端
    A->>B: 初始化并选择测试分支
    B->>C: 调用该分支的寄存器读写
    C-->>A: 将调用状态用于循环判断
```

## 工程实践

先检查目标型号与示例目录和依赖，明确哪些示例会写位置寄存器；只读验证请与主动驱动演示分开。

## 局限与风险

- 循环程序不是耐久寿命结果，不保证所列演示都适用于任一协议或手型。
- 未见固定快照根目录独立许可证，不由示例公开推断再分发授权。
- 本次只静态核对公开文档、许可和源码，未运行 SDK、连接硬件或验证调用时延。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [机器人操作](../tasks/manipulation.md)
- [国内具身智能开源全景](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)

## 参考来源

- [固定源码与一手核对范围](../../sources/repos/roh_demos.md)
- [官方项目仓库](https://github.com/oymotion/roh_demos)

## 推荐继续阅读

- [固定版本的主要入口](https://github.com/oymotion/roh_demos/blob/ca7d67fe30cd3d9ec002f973c10cea461d02e326/loop_test/loop_test.py)
