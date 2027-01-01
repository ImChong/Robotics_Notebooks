---
type: entity
project_id: babon-breath
title: "BREATH：可编辑的数字人体外观、服装和解剖双生"
project: https://github.com/Babon-Innovations-b-v/breath
code: https://github.com/Babon-Innovations-b-v/breath
tags: [digital-human, body-model, human-motion, simulation, 3d-reconstruction]
status: complete
updated: 2027-01-01
summary: "从照片与配置生成可编辑、可动画的人体外观和服饰；借助 SOMA 映射、Newton 布料及 MOTOR 逆动力学形成多层人体数字孪生演示，不是静态照片测量真实肌力。"
original:
  - ../../sources/repos/babon-breath.md
sources:
  - ../../sources/repos/babon-breath.md
related:
  - ./paper-motor-babon.md
  - ./soma-x.md
  - ./kimodo.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./newton-physics.md
---

# BREATH：可编辑的数字人体外观、服装和解剖双生

## 一句话定义

BREATH（Building Realistic, Editable, Anatomical Twins of Humans）是 Babon Innovations B.V. 的 MIT 人体生成软件，将一张照片作为外观参考，结合人体形态、服饰和运动资产，得到可编辑的皮肤、骨架、发型、衣物和动画；内部骨骼肌肉由独立 MOTOR 估计，不能据此从静态照片读出真实肌力。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| BREATH | Building Realistic, Editable, Anatomical Twins of Humans | 人体外观/服饰数字孪生 |
| SOMA | Standardized Open Motion Avatar | 统一人体 mesh/rig 表示 |
| MHR | Momentum Human Rig | 参数化人体身份模型 |
| MOTOR | Musculoskeletal Optimisation Through Open Robotics Simulation | 肌骨逆动力学分析 |
| SCORE | Synthesising Complete, Owned, Responsive Environments for Simulation | 环境生成和调度框架 |

## 核心信息

| 项 | 核查 |
|---|---|
| 机构 | Babon Innovations B.V.（荷兰乌得勒支） |
| 代码/演示 | [BREATH](https://github.com/Babon-Innovations-b-v/breath) · [MOTOR](https://github.com/Babon-Innovations-b-v/motor) · [SCORE](https://github.com/Babon-Innovations-b-v/score) · [2026-12-12 官方 demo](https://github.com/Babon-Innovations-b-v/score/releases/tag/people-2026-12-12) |
| 固定源码 | 1ff2dfeb（2026-12-12），MIT，Python 3.11/3.12；关联外部资产单独许可 |
| 正式论文 | BREATH 官方仓库未列独立论文；另见 MOTOR working draft |

## 为什么重要

人形学习数据常沿「图像/视频→人体表示→参考动作」流动。BREATH 的可编辑外观和材质、内层 SOMA 与肌骨求解分离，适于构建可重定向的研究资产并检验物理建模假设。生成外貌、动作合理性和动力学真实性须使用不同的验收指标。

## 核心原理

- TRELLIS.2 生成整个人物带衣物的 3D 模型，拆分并精修；SAM 3D Body 的 MHR 形态与位姿反解到 SOMA-X，按给定身高确定比例，与生成 mesh 对齐。源码记录给定身高、头部 close-up、服装模型、布料类型、鞋、步态等材料，非直接的一图传感重建。
- SCORE 跑完整人物路线：身形、walk timeline、鞋、逐件服装 carry、干净 sheet、Newton 布料模拟、bind 与 Blender Cycles 渲染；BREATH 作为独立库提供模块，SCORE 提供 runner、GPU queue、资源和卡预算。
- peel 对同一 walk 逐层画出 clothing/skin/SOMA/MyoFullBody；把低模顶点和 skin weights、27 关节的 segment world transforms、floor triangles、给定/估计质量写给 MOTOR；MOTOR 求解结果渲染骨骼肌肉。生成的身体质量设为体积×1000 kg/m³，不是实际称量。

## 流程总览

```mermaid
flowchart TD
    P["照片与人物记录、已知身高"] --> T["TRELLIS.2 人体外观 mesh"]
    P --> H["SAM 3D Body MHR"]
    H --> S["SOMA-X PoseInversion 和体型拟合"]
    T --> S
    S --> C["衣服、鞋、头发和皮肤"]
    C --> N["SCORE 路线与 Newton 布料"]
    S --> W["给定或生成 walk 序列"]
    W --> J["peel：27-joint SOMA job"]
    J --> M["MOTOR 拟合和估计肌肉激活"]
    N --> B["Blender Cycles"]
    M --> B
    B --> V["同步外观和解剖层"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant R as SCORE route
    participant P as BREATH person record
    participant N as Newton cloth
    participant L as BREATH peel
    participant M as MOTOR run
    participant V as Blender render
    R->>P: 读取 record 与 sources
    R->>R: body、frames、shoes 和 garment carry
    R->>N: sheets、job 与模拟参数
    N-->>R: 布料轨迹与 walk gate
    R->>R: bind garments
    R->>V: 渲染 dressed walk
    L->>L: lods 和 made 读 own.npz 与 shod.npz
    L->>M: peel_motor 调用 run.run job.json
    M-->>L: out.json 与 out.npz
    L->>V: prepare 从已保存结果提取骨和肌肉
    V-->>R: 同步逐层演示
```

对应固定源 [SCORE route](https://github.com/Babon-Innovations-b-v/score/blob/880e94717/tools/characters/person/route.py)、[peel.py](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/breath/person/peel.py) 与 [peel_motor.py](https://github.com/Babon-Innovations-b-v/breath/blob/1ff2dfeb1f856bf5d81acb502e541540ce5f4274/breath/person/peel_motor.py)；分模块执行，不是唯一 CLI 从原图直接到力。

## 评测与对比

官方 release 说明为 299 帧步行及同一序列剥离，Blender Cycles 渲染，使用 MOTOR 018e37d。公开的是示例 MP4 与代码/人物记录，未见 BREATH 独立的大规模外貌误差、解剖精度、端到端推理延时或根据一张照片恢复真实动作的量化 benchmark。MOTOR 的实验室对照来自连续视频等输入，另见 [MOTOR 节点](./paper-motor-babon.md)。

## 工程实践

建议先准备 SOMA 数据结构、身高/质量标定、带时间戳和坐标系的多帧运动、服装和 grounded scene，再分别验收外观、脚/地面接触、冲击时动力学 residual。明确素材来源、各自许可证和隐私授权；不能把 MIT 主仓当作 SAM 3D Body 权重许可、所有第三方资产或可识别人物使用许可。SCORE route 需要已有素材记录、独立模型和渲染环境；本次核对 README、官方文档、关键源码/样例和 release 元数据，未运行生成、GPU、Blender 或付费服务。

## 局限与风险

单图中的遮挡、深度和绝对尺度存在不确定性；它不能提供未发生动作的实际肌肉发力或时间历史。肌骨力来自后续模型与优化，需真实力、肌电、运动捕捉等外部数据对照。项目对机器人的意义在于资产/运动表示和分析工具，未报告人形机器人真机成功率。

## 关联页面

- [MOTOR 肌肉力估计](./paper-motor-babon.md)：同序列的模型解剖层。
- [SOMA-X](./soma-x.md) 与 [Kimodo](./kimodo.md)：人体统一表示及可控运动生成。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)、[机器人动作重定向流程](../methods/robot-motion-retargeting-workflow.md)、[Newton](./newton-physics.md)。

## 参考来源

- [BREATH 官方源码和技术文档归档](../../sources/repos/babon-breath.md)

## 推荐继续阅读

- [SCORE 环境框架](https://github.com/Babon-Innovations-b-v/score)
- [score_lib 可追溯资产库](https://github.com/Babon-Innovations-b-v/score_lib)
