---
type: entity
project_id: robotics-forward-robot-skin-2026
tags: [blog, tactile-sensing, electronic-skin, dexterous-manipulation, sensor-selection]
status: complete
updated: 2026-12-21
project: https://mp.weixin.qq.com/s/kw-0xp2DyJ2_gnkAThw2wA
summary: "机器人前瞻采访七家上下游企业，比较视触觉、压阻、电容、磁式四条主要路线。工程重点是装手后读数一致、零点和时序、寿命与维护，而非单个规格冠军。"
original:
  - ../../sources/blogs/wechat-robotics-forward-robot-skin-2026-12-21.md
sources:
  - ../../sources/blogs/wechat-robotics-forward-robot-skin-2026-12-21.md
related:
  - ../overview/hub-tactile.md
  - ../methods/robot-sensor-integration.md
  - ../methods/tactile-impedance-control.md
  - ./tujian-electronic-skin.md
  - ./tashan-capacitive-tactile.md
  - ./xhand-1-pro-u.md
  - ./paper-lingbot-touch.md
  - ./paper-tacclaw-infinity.md
---

# Four Approaches to Robotic Skin · 机器人皮肤四条路线与整手验收

## 一句话定义

机器人前瞻 2026-12-21 的产业访谈记录了七家企业如何在**感知能力、布置、耐用与成本**之间做选择。最实用的判断是：先定义系统必须可靠识别哪些接触事件，再拿装到手上的数据决定用哪种传感器。

## 英文缩写速查

| 缩写 | 英文 | 本页含义 |
| --- | --- | --- |
| VTS | Vision-based Tactile Sensing | 用相机读内部弹性表面形变 |
| SNR | Signal-to-Noise Ratio | 有效接触信号相对噪声的强度 |
| ROI | Return on Investment | 维护、停机与改进成功率都计入的投入产出 |
| Taxel | Tactile Sensing Element | 阵列中的单个感测单元，密度不等于可分辨距离 |

## 为什么重要

例如抓黑色背包的同色拉环，手指一靠近就挡住相机。控制端真正需要区分的是「碰到布」和「已经捏稳拉环」，而不是只得到一个漂亮的压力图。反过来，手指弯曲或温升让传感器在无接触时也有输出，就可能误判成抓住了。这类误判只能在整手、运动与温度条件下排查。

## 核心机制

| 路线 | 直接读到什么 | 工程上先问什么 |
| --- | --- | --- |
| 视触觉 | 相机记录弹性层的接触形变 | 光路和算力能否放得下？磨损、换胶及复标后图像分布是否一致？ |
| 压阻 | 受力或形变带来的电阻变化 | 是否需要柔性大面积覆盖？长期持载、卸载或加热后，迟滞和零漂能否接受？ |
| 电容 | 受力引起的电极几何或介质变化，表现为电容变化 | 线束、屏蔽、相邻单元和周边物体会产生多少寄生耦合？接近觉不是所有器件都有。 |
| 磁式 | 弹性体中磁体位移引起的磁场变化 | 谁做温漂、外磁场和邻近磁体解耦？法向、切向需要什么标定？ |

四类是这篇报道重点调查的国内路线，不是穷举，也不对应四套固定的输出维度。三轴力、纹理、滑移和接近的能力都应按具体器件、标定与控制接口验证。

```mermaid
flowchart LR
    A["定义初触、滑移或稳握事件"] --> B["按指尖、指腹和掌心估计覆盖需求"]
    B --> C["候选换能方案与安装试件"]
    C --> D["空载热态、动态抓握与换件复标"]
    D --> E["比较闭环表现、误触发与维护成本"]
    E --> F["按失败样本调整传感布局与采集"]
    F --> B
```

这是基于采访整理的选型流程，不是公开代码的运行时序。

## 工程实践

1. **先签测量定义。** 将触发力、力值误差、重复性、零点漂移、空间分辨率分开；记录加载头面积、方向、预紧和温度。文章的 N/cm² 是压力口径，不能直接和 N 的最小识别力比较。
2. **先排除空抓。** 在同一机械手上记录空载屈伸、线束应变、热点温升，再按可控法向和切向载荷比对零点。保存原始信号、时间戳、动作与接触真值，不只看滤波后曲线。
3. **再做同任务对照。** 用相同物体、动作和失败条件，对比无触觉/有触觉的滑移检出、误触发、恢复成功与动作延迟。分开统计器件采样与闭环端到端时间。
4. **最后算部署账。** 耐久要说清是弯折、满量程加载，还是实际抓取。拿新件、老化件、换件复标三个状态复测；算上维护工时与停机。单次演示成功不等于长期有效。

## 局限与证据边界

- **68.49 亿元、30 家**是媒体的不完全统计，不作融资数据库或供应商报价使用；报道中的量产价格是券商情景测算，不是已成交价。
- 压阻样品的弯折循环，与电容样品的满量程法向加载不是同一耐久试验。所报各家测试次数、阈值和现场报价属于各方自述或采访估算，未见同夹具、同载荷、同环境的对打。
- XHAND 1 Pro 和 Pro-U 不是同一规格。普通 Pro 手册可核对 18 个传感器编号；不能把这个数迁到 Pro-U，或把访谈中的选型理由写成手册参数。
- 跨传感器编码是减少数据接口差异的一种办法，不等于更换硬件后无需标定、后训练或整手复验。未发现报告交易数据的逐笔公开底稿；未做器件实测。

## 关联页面

- [触觉与力觉知识链](../overview/hub-tactile.md)、[机器人传感器接口与集成](../methods/robot-sensor-integration.md)、[触觉阻抗控制](../methods/tactile-impedance-control.md)。
- 受访案例复用节点：[途见](./tujian-electronic-skin.md)、[他山](./tashan-capacitive-tactile.md)、[XHAND 1 Pro-U](./xhand-1-pro-u.md)。
- 作者研究入口复用：[LingBot-Touch](./paper-lingbot-touch.md) 是异构触觉表征；[TacClaw-Infinity](./paper-tacclaw-infinity.md) 是数据与采集工作，角色不同。

## 参考来源

- [机器人前瞻原文及核对范围](../../sources/blogs/wechat-robotics-forward-robot-skin-2026-12-21.md)

## 推荐继续阅读

- [GelSight 作者论文](https://www.mdpi.com/1424-8220/17/12/2762)与[磁场式三轴触觉作者论文](https://www.mdpi.com/1424-8220/16/9/1356)：对照换能机制与标定条件，不做脱离条件的数字排名。
- [XHAND 1 Pro 手册](https://docs.cloud.robotera.com/manuals/XHAND-1-Pro/v1.0/)与 [LingBot-Touch 代码](https://github.com/Robbyant/lingbot-touch)：分别从硬件接口和统一触觉表征接着读。
