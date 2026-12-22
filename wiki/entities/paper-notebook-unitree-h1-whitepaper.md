---
type: entity
project_id: notebook-unitree-h1-whitepaper
project: https://www.unitree.com/h1/
tags: [paper, humanoid-paper-notebooks, unitree]
status: complete
updated: 2026-12-22
venue: "Unitree Robotics · H1 / H1-2 技术规格"
code: "https://github.com/unitreerobotics/unitree_sdk2"
summary: "宇树 H1 与 H1-2 的质量、腿臂自由度和踝关节接口不同。按原笔记所引厂商双栏规格与 SDK2 示例核查复现前提。"
original: ../../sources/papers/humanoid_pnb_unitree-h1-whitepaper.md
sources:
  - ../../sources/repos/unitree_sdk2.md
  - ../../sources/papers/humanoid_pnb_unitree-h1-whitepaper.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Unitree H1 Humanoid Robot Whitepaper & Specifications

## 一句话定义

这份硬件笔记对照宇树 H1 和 H1-2 的厂商规格，说明换机型时为什么要重查动作维数、质量和关节映射。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degree of Freedom | 机构可独立运动的维数 |
| SDK | Software Development Kit | 机器人开发接口与示例 |
| PR | Pitch and Roll | 脚踝俯仰与横滚的等效串联坐标 |
| FSM | Finite State Machine | 机器人当前运行状态的表示 |

## 为什么重要

同样标注 H1 系列，H1-2 每腿多一个踝部自由度、每臂多三个腕部自由度。仅凭相同的膝关节峰值扭矩，无法判断同一套控制策略是否适配。

## 核心机制

| 厂商参数 | H1 | H1-2 |
|---|---:|---:|
| 质量 | 约 47 kg | 约 70 kg |
| 单腿 / 单臂自由度 | 5 / 4 | 6 / 7 |
| 膝关节极限扭矩 | 约 360 N·m | 约 360 N·m |
| 标示移动速度 | 3.3 m/s | 低于 2 m/s |
| 电池能量 | 864 Wh | 864 Wh |

以 H1-2 脚踝为例，模型使用俯仰和横滚坐标，电机实际驱动的是并联机构的 A、B 关节。SDK2 说明的 PR 模式由机端完成转换。

```mermaid
flowchart LR
  P["俯仰与横滚目标、前馈力矩和增益"] --> I["H1-2 的 PR 接口"]
  I --> K["机端运动学与动力学转换"]
  K --> AB["A、B 两个驱动关节"]
  AB --> J["并联踝运动"]
  J --> Q["俯仰与横滚测量值"]
  Q --> E["与期望轨迹对照"]
  P --> E
```

## 工程实践

先核对机器人型号、关节名称和顺序，再核对仿真模型的关节坐标与机端工作模式。厂商列出的标准计算配置为 i5 与 i7，Orin NX 属选配，复现实验需注明实机配置。

## 源码运行时序图

下面单独追踪 **H1 高层状态查询**。它与上图的 H1-2 低层踝关节接口分属不同示例。官方 SDK2 的 `example/h1/CMakeLists.txt` 将 `h1_loco_client_example.cpp` 编译为 `h1_loco_client`。

```mermaid
sequenceDiagram
  participant M as h1_loco_client 的 main
  participant C as ChannelFactory
  participant L as h1::LocoClient
  participant S as 运动服务
  M->>C: Init(0, network_interface)
  M->>L: Init() 注册接口，SetTimeout(10.f)
  opt 参数中包含 get_fsm_id
    M->>L: GetFsmId(fsm_id)
    L->>S: Call(ROBOT_API_ID_LOCO_GET_FSM_ID)
    S-->>L: 返回码与数据
    L->>L: FromJsonString 解析整数
    L-->>M: 写入 fsm_id，返回调用结果
    M->>M: 打印 fsm_id
  end
```

示例直接打印编号。集成时还要核对调用返回码及数据有效性。本次只做源码核对，未连接真机。

## 实验与评测

SDK2 的 H1-2 踝关节说明展示了悬挂状态下的正弦轨迹跟踪，比较左右踝的期望与实测角度。它没有报告负重行走的跟踪误差。上表移动速度也没有统一赛道和负载的对照协议。

## 结论

迁移 H1 系列策略前，应先把关节模型和接口与目标机型逐项对齐。

- 以腿、臂和腰的关节名核查动作维数，另记末端选件。
- 对并联踝先确认接口使用的坐标系，再比较跟踪误差。
- 电池容量只给出能量，估算续航还需实测任务功耗。

## 与其他工作对比

比较使用不同本体的运动论文时，分别记录是否使用外部定位、机载感知与附加计算设备。接口细节见 [Unitree SDK2](./unitree-sdk2.md)。

## 局限

“Whitepaper”是上游笔记标题的一部分。笔记注明依据厂商产品页整理，未查到另发的同题白皮书。此处按原笔记引用的规格表核对，保留原节点和标题。

## 关联页面

- 分类父节点：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Humanoid Locomotion (人形机器人移动)](../tasks/humanoid-locomotion.md)：Unitree H1 全尺寸电驱人形平台为动态双足行走与后空翻等高爆发全身移动研究提供主流硬件载体。
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：Unitree H1 配套 SDK 与机载算力接口定义了底层关节控制与高层策略部署之间的机器人控制系统边界。

## 参考来源

- [规格与版本归档](../../sources/papers/humanoid_pnb_unitree-h1-whitepaper.md) · [宇树双机型参数表](https://www.unitree.com/h1/)（2026-12-22）
- [原笔记存档](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/ecaea22b9df92b15818b2ad3a282c532100cb264/papers/_archived/12_Hardware_Design/Unitree_H1_Whitepaper/Unitree_H1_Whitepaper.md) · [SDK2 归档](../../sources/repos/unitree_sdk2.md)
- [高层客户端入口](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/example/h1/high_level/h1_loco_client_example.cpp) · [GetFsmId 实现](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/include/unitree/robot/h1/loco/h1_loco_client.hpp#L42-L52)

## 推荐继续阅读

- [H1-2 并联踝控制与跟踪试验](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/example/h1/README_zh.md)
