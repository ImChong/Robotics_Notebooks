---
type: entity
project_id: sole-searching
arxiv: "2612.01397"
project: https://genrobo.github.io/SOLE/
status: complete
updated: 2026-12-04
tags: [paper, humanoid, locomotion, perceptive-locomotion, sim2real, affordance]
summary: "SOLE 用模拟落足生成支撑概率，训练机载地形和落足感知，再将其用于强化学习，在 Unitree G1 上零样本跨越稀疏支撑地形。"
original:
  - ../../sources/papers/sole_searching_arxiv_2612_01397.md
sources:
  - ../../sources/papers/sole_searching_arxiv_2612_01397.md
  - ../../sources/sites/sole-searching-demo.md
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-watch-your-step.md
  - ./terrain-grounded-imagination.md
---

# SOLE Searching：用模拟落足学习人形机器人该踩哪里 | Simulated Foot Drops for Perceptive Humanoid Locomotion

## 一句话定义

SOLE 先在仿真中丢下带踝关节与负载的脚，学习不同位置能否撑住，再让机载 LiDAR 与深度感知预测这张图，供同一 G1 步态策略在多种地形选落点。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SOLE | Simulated Outcomes for Legged Exteroception | 以仿真中的落足结果监督支撑预测 |
| LiDAR | Light Detection and Ranging | 获取周围距离观测 |
| ConvGRU | Convolutional Gated Recurrent Unit | 融合当前扫掠与历史地形信息 |
| RL | Reinforcement Learning | 训练速度条件步态 |
| WASM | WebAssembly | 网页里运行 MuJoCo 的后端 |

## 为什么重要

高度图能表示哪里有平面，却不能直接表示脚压在台阶边、细梁或踏脚石上会不会翻转、落空或打滑。SOLE 把这样的交互结果做成训练前可批量生成的标签；它不是一个脱离脚型、载荷和摩擦条件的通用安全地图。

## 核心机制与流程

```mermaid
flowchart TD
    A["离线模拟脚与踝关节落足"] --> B["拟合落足支撑概率标签"]
    B --> C["用模拟 LiDAR 和深度训练循环感知"]
    B --> D["用低支撑终止和奖励塑形训练步态"]
    C --> E["冻结编码器：输出高度、支撑概率及不确定度"]
    E --> D
    D --> F["G1 机载闭环：八处地图查询和局部落点区域"]
```

- **落足标签：** 对 21 类训练地形进行约 800 万次落足，变化条件包含摩擦、负载和扰动。模型学习这些条件下撑住的概率，不依赖早期步态已经会到达那里。
- **机载感知：** LiDAR 与深度扫掠进入循环记忆与 U-Net 解码器，预测高度、支撑概率与不确定度。策略读预测量，不直接读仿真真值标签。
- **策略训练：** 在冻结感知的情况下通过可微学习动力学优化步态，用仿真的低支撑标签终止或惩罚危险落足；部署不需要那个动力学训练模型。图龄作为输入，不能假定感知和控制同频。

## 公开网页运行时序

```mermaid
sequenceDiagram
    participant U as 网页输入
    participant S as sim_worker
    participant P as perc_worker
    participant O as ONNX Runtime Web
    U->>S: 从浏览器加载场景与速度命令
    S->>S: MuJoCo WASM 推进并模拟传感
    S->>P: 发送扫描和循环感知输入
    P->>O: 调用完整或拆分的感知图
    P-->>S: 交回高度、预测落足图及不确定度
    S->>O: 调用策略输出关节动作和地图查询位置
    S-->>U: 更新模拟状态和可视化
```

已下载并在 CPU 上用零输入跑通网页策略及三份感知 ONNX，检查形状和有限值；未运行浏览器闭环、训练或真机。

## 实验与评测

- **仿真表 2：** 34 类地形综合成功率 95.0%，同训练器只用高度为 88.8%，使用机载感知的 AME-2 学生为 84.1%。HARD 分别 74.7%、47.2%、51.0%；成功是走出 3.5 m 且未跌倒，不能读成真机成功率。
- **训练图 7：** 约 12k 迭代（单 GPU 3.6 小时）达到只用高度策略 26k 迭代的最终水平，约半数迭代不是所有机器人或硬件的固定加速比。
- **真机表 4：** 楼梯 10/10、踏脚石 7/10、组合路线 4/5，运行扶梯向上 3/3、向下 2/3，户外路缘及树枝等连续走 7 分钟无跌倒。真实样本有限，不与仿真统计合并。

## 与其他工作对比

与 [Watch Your Step](paper-watch-your-step.md) 先关注未来落点的思路相近，但 SOLE 另外从模拟脚与地形交互得到感知和训练标签。[Terrain-Grounded Imagination](terrain-grounded-imagination.md) 在可微世界模型中利用地形查询训练；SOLE 的区分点是显式拟合足部接触支撑、再监督机载感知，不把它等同于动态预测本身。

## 工程实践

- 附录 J 的两台 G1 板端记录共 37 分钟：10 Hz 感知推理中位数 10.7 ms，从扫掠结束到地图就绪 46.1 ms；50 Hz 策略一步 2.9 ms。图龄中位数 51.2 ms、P99 108.6 ms。分别记录这些量，不能以感知推理耗时代替感知到执行延迟。
- 以实际脚形、传感配置和动作接口为复验前提。网页交付的模型有可读的尺寸、关节元数据和校验哈希，不能未经验证直接作为真机部署包。

## 局限与风险

模拟只建模足与踝的局部接触，是对全身承载的近似。落足概率不保证零跌倒，实机中不断移动的地形依赖时延和状态估计。没有核实公开完整训练数据和部署源码。

## 结论

先预测「这一脚能不能撑住」，再让全身策略根据感知噪声和延迟使用该预测，有助于稀疏支撑场景的学习；证据仍须按地形、仿真与真机条件分别验收。

## 关联页面

- [楼梯与障碍感知运动](../tasks/stair-obstacle-perceptive-locomotion.md)
- [人形运动控制](../tasks/humanoid-locomotion.md) · [Sim2Real 工作流](../methods/sim2real-transfer-workflow.md)

## 参考来源

- [论文全文及附录归档](../../sources/papers/sole_searching_arxiv_2612_01397.md) · [网页模型、源码及实测记录](../../sources/sites/sole-searching-demo.md)

## 推荐继续阅读

- [官方交互仿真](https://genrobo.github.io/SOLE/#play) · [Watch Your Step](paper-watch-your-step.md)
