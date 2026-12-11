---
type: entity
tags: [patent, humanoid, hardware, xpeng, iron, body-head-arm]
status: complete
updated: 2026-12-11
related:
  - ../overview/xpeng-iron-54-patents-technology-map.md
  - ../concepts/joint-module-self-development-workflow.md
  - ../overview/humanoid-hardware-101-integrated-actuators.md
  - ../entities/paper-xpace.md
  - ../tasks/loco-manipulation.md
original: ../../sources/patents/xpeng_iron_patents_cn.md
sources:
  - ../../sources/patents/xpeng_iron_patents_cn.md
  - ../../sources/blogs/wechat_xpeng_iron_54_patents_2026-09-24.md
summary: "小鹏 IRON CN119017408A：虎克铰与双驱动头部三轴机构（2024-11-26 公开/公告）；虎克铰连接动平台，三组两两垂直转轴；双驱动同步/异步产生俯仰与侧倾，另组带轮实现水平转向。…"
---

# 小鹏 IRON · 虎克铰与双驱动头部三轴机构（CN119017408A）

专利 **CN119017408A**（*虎克铰与双驱动头部三轴机构*，小鹏机器人 / IRON 相关布局，2024-11-26）公开 **本体·头颈·机械臂** 方向的结构或控制方案 — 编译自 [54 项专利盘点](../../sources/blogs/wechat_xpeng_iron_54_patents_2026-09-24.md)（AI工业 / 微信公众号，2026-09-24）。

## 一句话定义

**虎克铰连接动平台，三组两两垂直转轴；双驱动同步/异步产生俯仰与侧倾，另组带轮实现水平转向。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CN | China National Patent | 中国国家知识产权局专利公开/授权号 |
| IRON | XPeng Humanoid Robot | 小鹏人形机器人产品系（含 IRON-R01 等） |
| DoF | Degrees of Freedom | 机构自由度或控制维度 |
| WBC | Whole-Body Control | 全身协调控制（步态/遥操作类专利常相关） |

## 为什么重要

- **IRON 硬件栈信号：** 与 [XPACE](../entities/paper-xpace.md) 等公开论文侧重 **学习栈** 不同，本件反映 **小鹏在 本体·头颈·机械臂 上的机构/控制专利布局**。
- **选型参照：** 读 IRON 肩/膝/手/步态实现时，可将公开专利与 [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md) 对照，理解 **直线执行器、十字轴、连杆传力** 等工程取舍。
- **非等同量产：** 专利披露 **≠** 当前 IRON 量产 BOM；仅作 **技术路线与优先级** 线索。

## 核心机制与方法要点

虎克铰连接动平台，三组两两垂直转轴；双驱动同步/异步产生俯仰与侧倾，另组带轮实现水平转向。

| 字段 | 内容 |
|------|------|
| 专利号 | CN119017408A |
| 类别 | 本体·头颈·机械臂 |
| 公开/公告 | 2024-11-26 |
| 权利人 | 小鹏机器人相关主体（以专利局登记为准） |
| 开源 | **不适用** — 专利文本公开，无代码仓库 |

## 机制与架构图

```mermaid
flowchart LR
    DUAL["双驱动 (同步 / 异步)"] --> HOOKE["虎克铰与动平台 (三组两两垂直转轴)"]
    BELT["另一组带轮驱动"] --> HOOKE
    DUAL -. "同步或异步" .-> PR["俯仰与侧倾自由度"]
    BELT -. "带轮传动" .-> YAW["水平转向自由度"]
    HOOKE --> HEAD["头部三轴运动输出"]
```

## 工程实践

### 源码运行时序图

**不适用**：公开专利文本无配套官方开源代码仓库（2026-12-11 已核对 [Google Patents CN119017408A](https://patents.google.com/patent/CN119017408A/zh) 公开文本，权利要求共 12 项）。

## 常见误区或局限

- **误区：「专利标题 = 已量产功能」。** 申请/授权文本为 **布局与实施例披露**，量产可能迭代或仅部分采用。
- **局限：** 2026-12-11 已核对 [Google Patents CN119017408A](https://patents.google.com/patent/CN119017408A/zh) 公开文本（权利要求共 12 项），但专利仍不含实机力矩/带宽实测与量产 BOM。

## 关联页面

- [小鹏 IRON 54 项专利技术地图](../overview/xpeng-iron-54-patents-technology-map.md)
- [XPACE（小鹏 WAM）](../entities/paper-xpace.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [自研关节模组流程](../concepts/joint-module-self-development-workflow.md)
- [集成执行器](../overview/humanoid-hardware-101-integrated-actuators.md)
- [Parametric CAD Workflow · 参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：对照虎克铰与双驱动三轴头部机构的几何约束检查及参数化 CAD 机械建模流程。

## 参考来源

- [小鹏 IRON 54 项专利索引（CN）](../../sources/patents/xpeng_iron_patents_cn.md#cn119017408a)
- [微信公众号盘点归档](../../sources/blogs/wechat_xpeng_iron_54_patents_2026-09-24.md)

## 推荐继续阅读

- Google Patents：[CN119017408A](https://patents.google.com/patent/CN119017408A/zh)
- [小鹏 IRON 54 项专利原文链接](https://mp.weixin.qq.com/s/R7Qi2iv1eNfm3yh2s_PUCg)
