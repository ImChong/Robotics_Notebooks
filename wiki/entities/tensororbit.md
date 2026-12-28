---
type: entity
project_id: tensororbit
project: https://www.tensorworld.com/blog/orbit/v1.0/
status: complete
updated: 2026-12-28
tags: [world-models, simulation, manipulation, sim2real]
summary: "TensorWorld 的动作条件世界模拟器从初始影像预测机器人交互后果，支持在学习式环境中闭环修改控制程序，再用真机验证。"
original:
  - ../../sources/blogs/tensorworld-tensororbit.md
sources:
  - ../../sources/blogs/tensorworld-tensororbit.md
related:
  - ./tensoraxiom.md
  - ../methods/generative-world-models.md
  - ../methods/agentic-manipulation-policies.md
  - ./paper-real2worlds2real.md
---

# TensorOrbit：可闭环训练的物理世界模拟器 | TensorOrbit: Bringing Physical Reality into the Tensor World

## 一句话定义

TensorOrbit 由物原科技（TensorWorld）发布，用一个动作条件世界模型预测机器人操作后果，让智能体根据模拟观测改进控制程序，再把程序放到真机上验收。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WM | World Model | 给定观测和动作预测后续状态或画面的模型 |
| EEF | End Effector | 机械臂末端执行器；轨迹指定末端位置和姿态 |
| Sim2Real | Simulation to Real | 将模拟环境内学到的控制程序迁移到真机 |

## 为什么重要

评估一条固定轨迹时，模型只需预测它的后果；让策略在其中练习，预测出的结果还须能为下一动作提供正确依据。对布料、拉链等任务，模拟器是否呈现指尖打滑、接触后的形变和未完成的动作，会直接影响策略学到什么。

## 核心机制与流程

单图或短视频提供初始条件。TensorOrbit 在潜在表示中预测指定末端轨迹及夹爪指令引起的变化，生成前视和两个腕视画面。官方描述的环境预测不依赖显式场景重建或单独的数值求解器。试验内的反馈用于选择下一动作块；试验之间，编码智能体利用执行记录修改抓取姿态、感知阈值或运动逻辑。这里的「策略学习」指迭代控制程序，不代表在每次试验后对世界模型重新训练。

```mermaid
flowchart LR
    A["初始图像或短视频"] --> B["TensorOrbit：场景潜在表示"]
    C["任务目标"] --> D["编码智能体编写或修订控制程序"]
    D --> E["程序根据观测选择动作块"]
    E --> F["末端轨迹与夹爪指令"]
    B --> G["预测接触、运动与形变"]
    F --> G
    G --> H["前视与双腕观测"]
    H -->|"试验内反馈"| E
    H --> I["执行记录"]
    I -->|"试验间修订"| D
    D -->|"冻结程序后部署"| J["真机独立验收"]
```

## 实验与评测

以下数据为 [TensorWorld 官方报告](https://www.tensorworld.com/blog/orbit/v1.0/) 所报，不是独立复现。

| 结果 | 范围及口径 |
|---|---|
| 72.6%–92.3% | §2.3 的 30 秒隐藏模型标签的成对偏好，真实录像作为参照、模型标签隐藏、左右随机、平局各计半票。低端是 Cosmos 3，高端是 Genie 4。TensorOrbit 与 Cosmos 3 接收轨迹和夹爪指令，其他被测模型接收动作描述文本；这不是统一数值动作接口的对比，也不是成功率。 |
| 85% 真机成功；约 2 小时学习、约 3 分钟执行 | §3.4 的 10 项任务，每项 10 种布局。重建仿真为 47%／约 3.5 小时／约 3 分钟，真机反复学习为 88%／数天／约 3 分钟，在线直接执行为 97%／不适用／约 12 分钟。「数天」是单人单机处理 10 项任务的总时间；另外两种学习环境可并行。 |
| 近两分钟；约 10 秒；约一百万场景 | 分别指一组长程预测展示、一张桌面照片的建场时间、团队报告的环境总数。三者都不是平均可稳定仿真的时长，也不是训练时长或公开数据规模。 |

## 与其他工作对比

[Real2Worlds2Real](paper-real2worlds2real.md) 从真实场景构造数字孪生及变体，在可执行的仿真中训练；TensorOrbit 用条件世界模型直接提供下一观测，智能体迭代的是控制程序。可并列比较接触是否可信、布局变化是否可覆盖、冻结策略是否迁移，不宜直接比较两个项目的成功率。

## 工程实践

先用保留的真机轨迹核对接触建立、滑移和释放，再用固定预算测试闭环。对每批布局单独记录建场耗时、策略搜索总耗时和真机回合耗时。把控制程序冻结后再上机验收，并把真机调整量另列，避免将部署调试计入零样本结果。

| 项目 | 复现边界 |
|---|---|
| 源码运行时序图 | **不适用**：公开技术博客提供预设交互和回放，未提供可运行的模型、训练或部署入口。 |

### 源码运行时序图

**不适用**：公开技术博客提供预设交互和回放，未提供可运行的模型、训练或部署入口。 |。

## 局限与风险

盲评衡量人对预测和录像的相似性判断，不是力、摩擦系数或接触点误差。30 项真机视频是能力展示，不等于每项都做了重复统计；跨本体示例中控制程序分别学习。早期访问申请不等于开源，未核实完整场景和模型权重可下载。

## 结论

这项工作的工程价值是把动作后果预测作为控制程序的训练反馈；选型时，应优先看被冻结的程序如何在真机上表现，而不是只看生成画面或建场速度。

## 关联页面

- [TensorAxiom](tensoraxiom.md)：官方称为 TensorOrbit 底层技术之一；跨方程物理场预训练与具身动作条件观测预测分别验收。

- [生成式世界模型](../methods/generative-world-models.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [TensorWorld 官方博客及核对归档](../../sources/blogs/tensorworld-tensororbit.md)

## 推荐继续阅读

- [TensorOrbit 官方案例与对照](https://www.tensorworld.com/blog/orbit/v1.0/)
