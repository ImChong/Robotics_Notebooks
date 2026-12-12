---
type: entity
tags: ["paper", "wbc", "inverse-kinematics", "stack-of-tasks", "hmi-papers"]
status: complete
updated: 2026-12-12
code: https://github.com/stack-of-tasks/sot-core
venue: "IEEE ICAR 2009"
project_id: paper-hmi-stack-of-tasks
original:
  - ../../sources/papers/mansard-stack-of-tasks-icar-2009.md
summary: "Stack of Tasks（HMI P003）：把任务、约束、雅可比与求解器组织成可动态插拔的软件任务栈，用零空间递归完成人形广义逆运动学。"
related:
  - ../concepts/hqp.md
  - ../concepts/tsid.md
  - ../concepts/whole-body-control.md
  - ./paper-operational-space-formulation.md
  - ./crocoddyl.md
sources:
  - ../../sources/papers/mansard-stack-of-tasks-icar-2009.md
  - ../../sources/papers/hmi_p003_hmi-stack-of-tasks.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# Stack of Tasks（协作人形机器人的广义逆运动学任务栈，HMI P003）

**Stack of Tasks**（*A Versatile Generalized Inverted Kinematics Implementation for Collaborative Working Humanoid Robots: The Stack of Tasks*，2009）收录于具身智能研究室 [论文与项目总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md) **P003**，主分类为 **工程与实机部署**。本页为独立论文详情，以作者的 HAL v1 稿件为原始证据；HMI 保留为策展入口。

## 一句话定义

把任务、约束、雅可比与求解器组织成可动态插拔的软件任务栈，用零空间递归完成人形广义逆运动学。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SoT | Stack of Tasks | 可动态组合的层级任务栈框架 |
| IK | Inverse Kinematics | 速度层广义逆运动学求解 |
| HQP | Hierarchical Quadratic Programming | 不等式约束下的层级优化扩展 |
| WBC | Whole-Body Control | 全身控制总称 |

## 为什么重要

机器人从走路切到在原地与操作者交互时，除了控制目标，还要改变数据的来源和任务优先级。SoT 区分数值求解与图编排：可以在运行中改接信号、切换任务，而不用把所有行为写成一条固定控制器。

## 核心原理

- 特征给出当前与参考值，任务把二者之差和雅可比转成希望达到的速度。§II 式 (8)–(9) 从高到低递归：先消除当前解在该任务产生的速度，再在已解任务的零空间里修正。
- §III 中，实体通过有类型、依赖控制时刻的信号相连，脚本配置参考和任务栈。OpenHRP 插件向图拉取当前时刻控制量；同一时刻无需重复计算相同的共享信号。
- §IV-C 还给出了测力输入：将接触处的实测力／力矩送入虚拟质量与阻尼模型，再通过加权伪逆写出柔顺任务。不要把这个扩展误读成全身接触力和力矩约束 QP。

```mermaid
flowchart LR
  Q["机器人状态与参考"] --> F["特征信号：值和雅可比"]
  F --> T["任务：误差与期望速度"]
  S["脚本切换与重接信号"] --> T
  W["腕部测力"] --> C["柔顺扩展中的虚拟质量与阻尼"]
  C --> T
  T --> N["按优先级递归求零空间速度修正"]
  N --> O["OpenHRP 获取控制输出"]
```

## 工程实践

区分脚本决定何时插拔任务、任务给出哪种误差、求解器计算何种控制量。评估应用时分别测信号图调度、SVD、上下游通信和执行周期，并在改变任务优先级或奇异值阈值时回归验证输出连续性。

## 源码运行时序图

下图核对的是现行官方 [sot-core 的固定提交](https://github.com/stack-of-tasks/sot-core/blob/1c36e63ba258b948761cac6564b995bbfbe2f3c6/src/sot/sot.cpp)，不是 2009 年 HRP-2 的 OpenHRP/CORBA 工程。未构建或运行。

```mermaid
sequenceDiagram
    participant C as 控制信号使用方
    participant S as Sot::computeControlLaw
    participant T as TaskAbstract 的信号
    participant U as SVD 和 updateControl
    C->>S: 读取 controlSOUT 的 iterTime
    S->>S: 读取可选 q0SIN 与 proj0SIN
    loop 每个优先级任务且仍有零空间
        S->>T: 重算 taskSOUT 和通常路径的 jacobianSOUT
        T-->>S: 目标向量与雅可比
        S->>U: 对投影雅可比求秩并计算速度增量
        U-->>S: 接受增量后更新剩余零空间
    end
    S-->>C: 返回控制速度
```

## 实验与评测

§IV 真机 HRP-2 展示 BSCW 协作流程、从走路切到与操作者柔顺交互，以及边走边接收遥操作力信号。§IV-D 报告约 **300 ns** 的本地信号图额外开销，以及约 **3 ms** 的遥操作实验控制律计算时间；二者不是同一个计时口径。§III-A 的 **5 ms** 为 OpenHRP 插件示例周期，不是远程通信或端到端响应测量。

## 结论

SoT 说明速度层的严格任务优先级如何与可动态重接的信号图结合。HRP-2 实验支持组件编排和柔顺交互的可行性，不表示通用力矩约束和部署安全已经验证。

## 局限与风险

- 速度层零空间递归本身不等同于不等式 HQP 或浮基逆动力学。论文中另有基于实测力的柔顺任务；该设计不能替代摩擦锥、驱动饱和或接触稳定性的检查。
- 论文的实验是具体 HRP-2 和中间件设定，不可直接移植历史计时；现行仓库的普通 SVD 分支以外另有可选的末级姿势加速。

## 与其他工作对比

Stack of Tasks 的定位是「速度层广义逆运动学的软件化框架」。与相邻页面的关键区别在于求解层次与约束表达能力：

| 维度 | 本工作（Stack of Tasks） | [OSF](./paper-operational-space-formulation.md) | [hqp](../concepts/hqp.md) | [tsid](../concepts/tsid.md) |
|------|--------------------------|-------------------------------------------------|---------------------------|-----------------------------|
| 方法族 | 可动态插拔的层级广义逆运动学任务栈 | 操作空间运动/力动力学 | 层级二次规划（原生含不等式） | 任务空间逆动力学 |
| 求解输出 | 广义速度/积分后的姿态命令 | 关节力矩 | 各层最优解（速度或力矩，视表述） | 加速度/接触力/关节力矩 |
| 约束处理 | 零空间递归（以等式为主，任务激活/不等式为扩展） | 动态一致映射 | 原生支持限位、避碰等不等式约束 | 动力学 + 接触约束 |
| 是否含接触力 | 普通 GIK 不求接触力；§IV-C 柔顺扩展读取测力 | 是，含力方向 | 视问题设定 | 是 |
| 关系/取舍 | 把任务/约束/求解器做成可独立测试的软件实体；柔顺任务可利用测力；不等同于接触力约束的逆动力学 | 提供其继承的任务空间动力学前驱 | 用不等式扩展 SoT 的硬约束表达 | 在 SoT 之上补齐动力学与力 |

## 关联页面

- [HMI 论文覆盖导读](../queries/hmi-papers-coverage.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [hqp](../concepts/hqp.md)
- [tsid](../concepts/tsid.md)
- [whole-body-control](../concepts/whole-body-control.md)
- [paper-operational-space-formulation](./paper-operational-space-formulation.md)
- [Robot Control System Architecture · 机器人控制系统架构](../methods/robot-control-architecture.md)：Stack of Tasks 将任务、约束、雅可比与求解器组织为可动态插拔的软件任务栈，是人形机器人分层控制架构的经典工程框架。
- [Newton's Method / Newton–Raphson（牛顿–拉夫森法）](../methods/newtons-method.md)：Stack of Tasks 在速度层通过任务雅可比与零空间递归求解广义逆运动学，与牛顿–拉夫森法及雅可比伪逆迭代同属一阶线性化求解脉络。

## 参考来源

- [Mansard 等作者原文归档（HAL v1）](../../sources/papers/mansard-stack-of-tasks-icar-2009.md)
- [sources/papers/hmi_p003_hmi-stack-of-tasks.md](../../sources/papers/hmi_p003_hmi-stack-of-tasks.md)
- [sources/repos/humanoid-motion-intelligence.md](../../sources/repos/humanoid-motion-intelligence.md)
- [HMI 论文总索引](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/README.md)

## 推荐继续阅读

- [代码](https://github.com/stack-of-tasks/sot-core)
- [HMI 逐篇解读 P003](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E8%AE%BA%E6%96%87%E9%80%90%E7%AF%87%E8%A7%A3%E8%AF%BB/P003.md)
