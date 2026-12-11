---
type: entity
project_id: tujian-electronic-skin
tags:
  - dexterous-hand
  - china
  - industry
  - humanoid-hardware
status: complete
updated: 2026-11-03
related:
  - ../concepts/tactile-sensing.md
  - ../overview/humanoid-hardware-101-sensing-end-effectors.md
  - ../concepts/dexterous-hand-industry-core-players.md
original:
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
sources:
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
summary: "途见科技做可拉伸、多模态的电子皮肤：文章给出 0.01 N/cm² 感知灵敏度、100 Hz 以上采样率、超过 100 万次使用寿命，并带温度感知。"
---

# 途见科技 可拉伸电子皮肤

**途见科技 可拉伸电子皮肤** 属于 [Zane Hub 灵巧手行业综述](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA) 的「感知专精（触觉器件）」。本页只整理文章表述；指标与价格未独立核实。

## 一句话定义

**途见科技做可拉伸、多模态的电子皮肤：文章给出 0.01 N/cm² 感知灵敏度、100 Hz 以上采样率、超过 100 万次使用寿命，并带温度感知。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度；文章强调应看「有效自由度」而非参数表自由度 |

## 为什么重要

- 在综述的行业分工里，它代表「感知专精（触觉器件）」这一类；横向对比见 [灵巧手行业核心企业与工程约束（Zane Hub 综述）](../concepts/dexterous-hand-industry-core-players.md)。

## 文章所述要点

- 文章称其电子皮肤强调可拉伸、多模态、高灵敏、长寿命，并支持温度感知。
- 兆威机电投资了途见科技，意图把传动与感知打包。

## 优势与边界（作者表述）

文章对感知专精类企业的共同判断：难点不是做出敏感单元，而是做出一致性好的阵列并在温度变化、反复受力后保持稳定；触觉赛道正被消费电子、汽车电子、医疗传感器企业「降维」进入，价格战可能很快到来。

## 核对

- 未访问企业官网或其他来源，文中数字均为作者表述，未核实。

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    Tujian["途见科技 (感知专精派)"] --> ESkin["可拉伸多模态电子皮肤 (0.01 N/cm2 灵敏度, >100 Hz, 含温度感知)"]
    Zhaowei["兆威机电 (微型传动投资方)"] -->|"传动与感知整合"| Hand["灵巧手整手系统"]
    ESkin --> Hand
    Hand --> Challenge["工程约束 (阵列一致性 / 温漂与反复受力稳定性)"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [tactile-sensing](../concepts/tactile-sensing.md)
- [humanoid-hardware-101-sensing-end-effectors](../overview/humanoid-hardware-101-sensing-end-effectors.md)
- [dexterous-hand-industry-core-players](../concepts/dexterous-hand-industry-core-players.md)
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)：高采样率可拉伸触觉电子皮肤接入灵巧手时，依赖传感器接口集成完成数据同步、校准与一致性标定。
- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md)：其多模态力与温度触觉反馈可为灵巧手基于触觉的阻抗控制提供接触力感知输入。

## 参考来源

- [wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md)
- [原文（微信公众号）](https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA)

## 推荐继续阅读

- <https://mp.weixin.qq.com/s/GgZdcerpXldZ0C_KvwFBoA>
