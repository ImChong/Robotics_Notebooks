---
type: entity
project_id: pieper-1968-manipulator-kinematics
venue: "Stanford PhD thesis (1968)"
url: https://ftpmirror.your.org/pub/misc/bitsavers/pdf/stanford/Stanford_CS_TR_Collection_2025-12-12/PDF/1968/CS-TR-68-116.pdf
tags: [paper, robotics, kinematics, manipulation]
status: complete
updated: 2026-12-14
related:
  - ../methods/robotic-manipulation-systems.md
  - ../methods/newtons-method.md
  - ../formalizations/inverse-kinematics.md
original:
  - ../../sources/papers/pieper-1968-manipulator-kinematics.md
sources:
  - ../../sources/papers/pieper-1968-manipulator-kinematics.md
summary: "给出满足特定关节轴几何条件的六自由度机械臂的解析逆解。"
---

# 计算机控制下的操作臂运动学 | The Kinematics of Manipulators Under Computer Control

## 一句话定义

给出满足特定关节轴几何条件的六自由度机械臂的解析逆解。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| IK | Inverse Kinematics | 从任务目标求关节配置或局部运动 |
| FK | Forward Kinematics | 用当前关节配置计算位姿 |

## 为什么重要

先区分求解器输出、关节控制参考与完整的闭环执行；它们的误差和实时性不能用一个指标替代。

## 核心机制与方法

当三个转动关节轴共点且其余三个关节为转动或移动关节时，论文给出归约到一元四次多项式再求其余变量的路径。后三轴共点的球腕只是常见实例；原文还分别讨论前三轴共点以及其他情况。

第三章把位置与姿态的逆问题写成空间机构的位移分析。第四章另给两条数值路线：Newton–Raphson 对变换连乘做局部展开，速度法用小螺旋位移构造线性增量；两者都靠中间目标或增量限制维持局部近似。第五章的离散关节搜索和第六章的避障不是解析逆解的推论，而是另外两个问题。

下图概括解析 IK 的工程用法；第五、六章的历史程序另见原文图 6.1–6.4 与附录 I–IV。未取得可运行源码。

```mermaid
flowchart LR
    A["检查关节轴构型"] --> B
    B["归约为低阶多项式"] --> C
    C["回代得到候选解"] --> D
    D["用正运动学与关节范围核验"]
```

## 评测与对比

- **数值逆解（§4.3，pp. 70–72）：** 在一款 6R 机构上用已知关节角生成目标，PDP-6 上每次迭代为 Newton–Raphson 0.140 秒、速度法 0.097 秒；伸直附近两者都变慢。是历史实现与有限测试，不是普适收敛或现代时延结论。
- **离散关节（§5.2–5.4）：** 平面和三维模型可以找到接近目标的位置，但相邻末端位置可能对应差别很大的关节构型。终点误差小，不代表切换途中可控。
- **避障（§6.2–6.4）：** 用平面、球和圆柱做几何检查，检查整条臂而不只末端；预测冲突后局部修改中间关节角。原文把程序接入 Stanford 电动机械臂的积木任务；狭窄障碍与多障碍间来回振荡仍是局限，不是完备规划器。

## 工程实践

先用 URDF 或机构图验证轴线确实交于一点，再逐支回代 FK；有关节零位或轴偏置时，要检查解析假设是否仍成立。

## 局限与风险

三转轴共点属于可解析归约的充分构型之一，不是任意 6R 的必要条件；第七章还区分可达位置与可任意定姿的区域。第八章对一般机构解数的讨论是当时的推断，不宜作为现代一般 6R 解数结论。

## 结论

给出满足特定关节轴几何条件的六自由度机械臂的解析逆解。

## 关联页面

- [机器人操作系统](../methods/robotic-manipulation-systems.md)
- [牛顿法](../methods/newtons-method.md)
- [相关技术条目](../formalizations/inverse-kinematics.md)

## 参考来源

- [书目与核对范围](../../sources/papers/pieper-1968-manipulator-kinematics.md)

## 推荐继续阅读

- [逆运动学：解析、雅可比与冗余](../formalizations/inverse-kinematics.md)
