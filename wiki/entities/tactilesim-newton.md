---
type: entity
project_id: tactilesim-newton
project: https://tactilesim.github.io/
status: complete
updated: 2026-12-12
tags: [simulation, tactile-sensing, dexterous-manipulation, contact, sim2real, newton]
original:
  - ../../sources/sites/tactilesim-scaling-touch.md
sources:
  - ../../sources/sites/tactilesim-scaling-touch.md
  - ../../sources/repos/newton-sensor-tactile.md
related:
  - ./newton-physics.md
  - ../concepts/tactile-sensing.md
  - ../methods/robot-simulation-integration.md
  - ../tasks/manipulation.md
summary: "NVIDIA 与 Sharpa 的触觉仿真：在 Newton 中用同一套水弹性压力模型推导接触力与指尖法向变形，结合实物压入标定，将仿真训练策略迁移到 Sharpa 灵巧手。"
---

# 基于 Newton 的水弹性触觉仿真 | Scaling Touch for Robot Dexterity through Simulation

## 一句话定义

让驱动手和物体运动的接触力，与策略看到的指尖变形图，由同一个压力平衡面推导，而不是各自计算。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SDF | Signed Distance Field | 描述表面内外距离，为计算压力场提供几何输入 |
| CoP | Center of Pressure | 接触压力中心；项目另用变形加权质心作为触觉对应量 |
| RL | Reinforcement Learning | 在仿真交互中训练机器人的控制策略 |

## 为什么重要

如果求解器用点接触施力、传感器再按穿透深度单独绘图，那么相同的 1 N 可能会因接触物形状不同而产生不同的读数误差。用同一压力规律可以减少这种错配，但**模型自洽不等于真机准确**：还要标定柔性指腹，并确认不同手上的传感器一致性。

## 核心机制

1. 给详细指腹和接触物生成 SDF，以局部深度和水弹性刚度定义压力场。这里的「水弹性」是接触近似，不是在模拟水流、液压或完整软体应变场。
2. 两个压力场在交叠区域相等的地方形成接触面。压力在面积上的积分给出力和力矩，由物理求解器更新手与物体的状态。
3. `SensorTactile` 使用碰撞流水线的同一压力规律，沿每个触觉采样点的内法线求压力平衡位置。输出是距离，API 单位为米；最多可还原为 240×240 的网格，不是原始相机像素或逐点三轴力。
4. 用真实指腹超过 30,000 次压入的外部测力和压头位姿校准。压头位姿用于计算变形目标，不代表测到了每个触觉点的真实位移。团队给出的指腹刚度区间和拇指区间适用于随附资产、Newton 1.9 与默认接触约简，不应原样移植到其他指腹。

```mermaid
flowchart TD
    A["指腹与物体几何"] --> B["SDF 与经标定的压力场"]
    B --> C["压力平衡接触面"]
    C --> D["积分得接触力和力矩"]
    C --> E["沿采样点法线求变形距离"]
    D --> F["求解器更新手与物体状态"]
    E --> G["触觉变形图与有效性状态"]
    F --> H["闭环策略输入"]
    G --> H
```

## 工程实践与局限

- **仿真一致性：** 球、杆和平边分别以 1 N 压入；螺钉转动和梁受扰时，比较求解器 CoP 与变形图的加权质心。说明在所测几何和对照配置下，模拟触觉更能跟随模拟接触，不是独立测得的真机压力场。
- **真机 Lego 插装：** 四种输入在仿真均为 85–87%；Sharpa 真机每组 20 次，连续变形图 16/20、单接触点加力 11/20、二值图 6/20、无触觉 1/20。策略还用本体感知与腕部相机。团队展示跨多只 Sharpa 手、无需逐手重新标定的部署；不能外推为任意灵巧手或任务的零样本迁移。
- **性能：** 手内旋转的指定配置在 RTX 6000 Ada、2,048 并行世界上，相对 PhysX/TacMap 的完整仿真步吞吐约 5.4 倍、仅触觉采样约 23 倍，不是端到端控制延迟。
- **公开范围：** 官方已提供 Newton 传感器和回放示例。项目页仍标注论文待发布，未见完整标定数据与训练管线的公开下载入口；本次未运行示例。

## 源码运行时序图

按 Newton v1.9.0 [官方回放入口](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/newton/examples/sensors/example_sensor_tactile.py) 与 [传感器实现](https://github.com/newton-physics/newton/blob/56dd2bfd51de05685693de631222687bfb5676ea/newton/_src/sensors/sensor_tactile.py) 静态核对。这里是**对录制姿态重算触觉**，不是上图的闭环仿真；没有 `collide()` 或 `solver.step()`。

```mermaid
sequenceDiagram
    participant R as 回放 Example
    participant P as CollisionPipeline
    participant K as Newton 正运动学
    participant S as SensorTactile
    participant V as Viewer
    R->>P: 初始化模型与水弹性参数
    P-->>S: 提供压力规律和候选接触对
    loop 每个录制姿态帧
        R->>K: 写入 joint_q 并调用 eval_fk
        K-->>R: 更新各刚体位姿
        R->>S: update(state)
        S-->>R: 返回法向位移和状态位
        R->>V: 转为毫米并显示遮罩后的变形图
    end
```

## 关联页面

- [Newton Physics](./newton-physics.md)：物理求解、资产及 GPU 碰撞流水线。
- [触觉感知](../concepts/tactile-sensing.md)：区分传感器的原始读数与推断的接触量。
- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：完整闭环需要接入求解器与策略。
- [机器人操作](../tasks/manipulation.md)：和插装、抓取及手内操作一起阅读。

## 参考来源

- [NVIDIA × Sharpa 官方技术文章与评测](https://tactilesim.github.io/) · [入库核对记录](../../sources/sites/tactilesim-scaling-touch.md)
- [Newton 水弹性接触官方文档](https://newton-physics.github.io/newton/stable/concepts/hydroelastic.html)
- [Newton v1.9.0 源码入口与复现边界](../../sources/repos/newton-sensor-tactile.md)

## 推荐继续阅读

- 先看[官方图 3 和图 8](https://tactilesim.github.io/#contact-h)理解为什么同样的 1 N 在不同几何下不能靠一个深度系数统一，再读 [SensorTactile API](https://newton-physics.github.io/newton/stable/api/_generated/newton.sensors.SensorTactile.html) 的状态位定义；把有效接触、零接触与未解读数分开记录。
