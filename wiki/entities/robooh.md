---
type: entity
project_id: robooh
project: https://gitcode.com/openharmony-robot
code: https://gitcode.com/openharmony-robot/manifest
tags: [openharmony, robotics, embedded, ros2, middleware, ethercat]
status: complete
updated: 2026-12-10
summary: "开源鸿蒙社区的机器人系统发行方案：2.0 以 OpenHarmony 6.1 LTS 为基线，组合 RoboFrame、IBMW、板卡适配与机器人通信组件。"
original:
  - ../../sources/sites/robooh-2-release.md
  - ../../sources/repos/robooh-2-source.md
sources:
  - ../../sources/sites/robooh-2-release.md
  - ../../sources/repos/robooh-2-source.md
related:
  - ../methods/robot-control-architecture.md
  - ../methods/robot-software-integration.md
  - ./igh-ethercat-master.md
  - ./painode-262-microros.md
---
# RoboOH 2.0 · 开源鸿蒙具身智能操作系统

## 一句话定义

**RoboOH 2.0** 是 OpenHarmony 社区维护的机器人系统发行方案，在 OpenHarmony 6.1 LTS 上集成机器人本体接入、模型推理、数据采集、中间件和板级驱动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LTS | Long-Term Support | RoboOH 2.0 使用的 OpenHarmony 基线类型 |
| IBMW | Intelligence Boom Middleware | 单独构建部署的机器人中间件 |
| DDS | Data Distribution Service | ROS 2 常用且 IBMW 支持的通信方式 |
| NPU | Neural Processing Unit | 模型推理的硬件加速器 |
| VLA | Vision-Language-Action | 可接入推理框架的一类视觉语言动作模型 |
| SWD | Serial Wire Debug | STM32F407 固件使用的调试与烧录接口 |

## 为什么重要

机器人控制系统不是一个模型或一个通信协议。RoboOH 2.0 提供了从操作系统、计算设备到应用和本体控制的参考组合，便于把 [机器人软件系统集成](../methods/robot-software-integration.md) 与 [机器人控制系统架构](../methods/robot-control-architecture.md) 分开检查：算法能加载、指令能送达、底层能按截止时间运行，是三项独立的验收。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 开源鸿蒙具身智能项目管理委员会（OpenHarmony Embodied AI PMC） |
| 发布 | 2.0 Release；2026-11-28 南京开源鸿蒙技术大会发布。华为承办大会，项目由开源鸿蒙社区共建 |
| 基线 | OpenHarmony 5.1.0 → OpenHarmony 6.1 LTS |
| 参考板卡 | 曦胧 RoboPi、贝启 BQ3588HM、贝启 Robo3588、星鸿 STM32F407 |
| 官方入口 | [发布公告](https://gitcode.com/org/openharmony-robot/discussions/5) · [源码清单](https://gitcode.com/openharmony-robot/manifest) · [板卡验证报告](https://gitcode.com/openharmony-robot/docs/tree/RoboOH-v2.0-Release/release-version/test-report/RoboOH-v2.0-Release) |

## 核心原理

- **RoboFrame（IB-Robot）** 把模型执行和本体适配分开。xpuVisor 通过 `ModelSession` 封装后端，部署仍需验证模型格式、算子与运行资源；Robot Runtime 用状态、能力和控制接口封装不同本体，观测／动作契约仍须与具体策略匹配。
- **IBMW** 统一发布订阅和远程过程调用接口，提供多种传输后端与调度执行器。Fast DDS 互通是其中一条路径，RoboFrame 仍有单独的 ROS 2 运行入口。IBMW 并非 RoboFrame 仓库内的子模块。
- **两条板级路径**：发布说明明确了 RoboPi 上的 [IgH EtherCAT 主站](igh-ethercat-master.md) 与 Linux 6.6 的实时适配；星鸿 STM32F407 则是 LiteOS-M 边缘控制节点，用 [micro-ROS](painode-262-microros.md) 对接 C30D 阿克曼底盘，车控固件走 USART3，另有以太网 UDP 方案。
- **RoboMaestro** 是大会资料使用的系统运行与调度名称。已核对的 2.0 manifest 中明确列出 RoboFrame 和 IBMW，未确认 RoboMaestro 单独的公开仓库，也不能将它等同于 IBMW。

```mermaid
flowchart TB
    A["策略推理、遥操作或具身 Agent"] --> F["RoboFrame：观测／动作契约与技能网关"]
    F --> X["xpuVisor ModelSession：模型后端适配"]
    F --> R["Robot Runtime：本体状态、能力与控制接口"]
    R --> C["ROS 2 与设备侧通信"]
    I["IBMW：独立通信与调度组件"] -.互通.-> C
    C --> M["STM32F407：micro-ROS 与底盘"]
    R --> E["RoboPi：IgH EtherCAT 主站适配"]
```

## 工程实践

### 源码运行时序图

**选用具身 Agent 的 Program 路径。** `embodied_pipeline.launch.py` 先编排本体与运行时就绪检查；在核对的 RoboFrame 提交里，`RosBridge` 向 `/embodied/execute_program` 请求，`skill_executor_node.py` 校验注册表身份、运行时与运动授权，获取执行租约后派发子技能并反馈。普通策略推理、遥操作和记录则从 `robot_config/launch/robot.launch.py` 进入，不必经过此 Program 路径。该时序为源码静态核对，未在板上运行。

```mermaid
sequenceDiagram
    participant L as embodied_bringup
    participant R as Robot Runtime
    participant A as Agent 的 RosBridge
    participant G as Capability Gateway
    L->>R: 启动本体并检查运行时就绪
    L->>G: 编排技能服务
    A->>G: ExecuteProgram 请求
    G->>G: 检查目录身份、运行状态与运动授权
    alt 拒绝准入
        G-->>A: 返回失败，不派发子技能
    else 获得执行租约
        loop 按计划的子技能
            G->>R: 通过已选绑定执行技能
            R-->>G: 状态与执行结果
            G-->>A: 反馈当前步骤
        end
        G-->>A: 返回执行终态
    end
```

1. **先分清镜像和源码。** 只做指定板卡的功能核验，可从公告选择对应镜像；需要复现构建时，使用 `RoboOH-v2.0-Release` 清单并记录子仓提交，不把 `master` 当成发布版。板卡清单可通过 `repo init -m` 缩小同步范围。
2. **先验证最小链路。** 从启动、版本、节点通信、观测／动作契约依次验收。板卡需要真机或模型依赖时，不用 SDK 模拟传输的结果代替物理仿真和真机测试。
3. **最后再测确定性。** 分别记录应用参考更新率、传输尾延迟、低层周期抖动，以及过期命令与断链后的恢复。EtherCAT 适配和 PREEMPT_RT 配置是验证起点，不是控制频率或安全等级承诺。

## 局限与风险

- **板卡验证有明确缺口。** 官方 Robo3588 表有 12 项扩展板功能「未调通」，含 GMSL2、DI/DO、LAN 与 CAN；STM32F407 清单 39 项中 3 项「部分通过」，涉及同步失败、网络故障和链路门控的部分场景。不能把有镜像等同于全接口通过。
- **中间件测试不能外推。** 公告的 P99 与内存改善来自特定对照与拓扑，不是从相机到执行器的整机闭环指标。不同板卡、后端、负载和实时配置需分别测量。
- **开放边界。** 已核对发布说明、公开源码、镜像索引和板卡验证表；未独立复测报告，也未确认所有发布展示本体都附带可下载、可复测的完整部署配置。

## 关联页面

- [机器人控制系统架构](../methods/robot-control-architecture.md)：区分任务层、控制周期、执行器接口。
- [机器人软件系统集成](../methods/robot-software-integration.md)：核对通信、协调与部署契约。
- [EtherCAT 协议](../concepts/ethercat-protocol.md) 与 [IgH EtherCAT Master](igh-ethercat-master.md)：对照现场总线与主站实现。
- [遥操作纵深 Stage 5](../../roadmap/depth-teleoperation.md#stage-5-下游闭环与进阶方向)：把采集、数据转换和策略部署接成闭环。

## 参考来源

- [RoboOH 2.0 版本说明及官方板卡验证](../../sources/sites/robooh-2-release.md)
- [发布版 manifest、RoboFrame 与 IBMW 源码核对](../../sources/repos/robooh-2-source.md)

## 推荐继续阅读

- [RoboFrame OpenHarmony 板端部署指南](https://gitcode.com/openharmony-robot/RoboFrame/blob/RoboOH-v2.0-Release/README.OpenHarmony.md)
- [IBMW 官方仓库](https://gitcode.com/openharmony-robot/IBMW)
