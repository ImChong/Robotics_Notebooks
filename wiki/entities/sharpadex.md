---
type: entity
status: complete
updated: 2026-12-12
project_id: sharpadex
tags: [dataset, tactile, dexterous-manipulation, data-collection, sharpa-robotics]
related:
  - ../tasks/manipulation.md
  - ../methods/tactile-impedance-control.md
  - ../concepts/tactile-sensing.md
  - ../concepts/contact-rich-manipulation.md
  - ./sharpa-robotics.md
  - ../concepts/visuo-tactile-fusion.md
  - ./paper-ftp-1.md
  - ./paper-uvta-human-tactile-dexterous-manipulation.md
sources:
  - ../../sources/datasets/health-rank500-413-sharpadex.md
  - ../../sources/blogs/wechat_tiannan_sharpa_academic_route_2026-10-22.md
summary: "SharpaDex v1.0：Sharpa 官方双臂真机遥操作数据集，59 项任务、28,993 条示范、约 300 小时，同步视觉、动作和指尖触觉。"
original: ../../sources/datasets/health-rank500-413-sharpadex.md
---

# SharpaDex：Sharpa 灵巧手触觉数据集

## 一句话定义

**SharpaDex v1.0** 是 Sharpa 公开的双手真机遥操作数据集，包含相机、关节动作和十指指尖触觉。官方 [数据卡](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0) 与[项目页](https://sharpadex.sharpa.com.cn/) 均可核对。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SharpaDex | —（文内仅称此名） | 数据集名，文内仅称 SharpaDex |
| 触觉 | Tactile | 指尖/手部接触信号 |
| FTP-1 | —（见 FTP-1 节点） | 跨传感器触觉预训练，同一路线 |

## 数据集速查

| 维度 | 官方 v1.0 数据卡口径 |
|---|---|
| 规模 | 59 项任务、28,993 条示范、32,396,172 帧，约 300 小时（30 fps） |
| 模态 | 四路相机、机器人动作、十指触觉形变图像与六轴力/力矩 |
| 许可证 | CC BY-NC 4.0；不可默认为允许商用 |
| 重定向就绪度 | 两只 Sharpa Wave W01，LeRobot v3.0 / v2.1；跨手结构须另做动作和触觉映射 |

## 为什么重要

- 触觉灵巧数据此前稀缺：库内 T-Rex 数据集约 50 小时量级（据其 Hugging Face 卡片，见 [T-Rex](./paper-trex-tactile-reactive-dexterous-manipulation.md)）；约 300 小时是官方数据卡按30 fps 统计的量级；与其他数据集比较还要对齐触觉覆盖和数据许可。
- 对应天南归纳的「路线三」：为 [FTP-1](./paper-ftp-1.md) 这类跨本体触觉表征提供数据。

## 流程总览

```mermaid
flowchart LR
  A["灵巧手真机触觉采集"] --> B["SharpaDex 300 h"]
  B --> C["触觉表征预训练"]
  C --> D["下游灵巧操作策略"]
```

上图是根据数据用途整理的示意，不表示官方提供了下游已训练策略。

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：本页为公开数据集；已核对发布卡、数据结构和浏览器查看器，不把数据加载或展示等同于配套策略运行。

## 结论

版本不同的打包不是额外数据。汇报规模需锁定同一导出，真实任务执行仍需另立评测。

## 常见误区与局限

- “最大”是发布方按公开且含触觉的示范时长声明，不是本库独立调查结论。
- 触觉图片、力/力矩数据和机器人动作需按各字段同步，模型迁移没有跨本体保证。

## 关联页面

- [Sharpa Robotics](./sharpa-robotics.md)
- [FTP-1](./paper-ftp-1.md) — 跨传感器触觉表征
- [UVTA](./paper-uvta-human-tactile-dexterous-manipulation.md) — 人类触觉数据采集
- [视触觉融合](../concepts/visuo-tactile-fusion.md)
- [Sharpa 学术路线三条主线（阅读坐标）](../overview/sharpa-academic-route-three-lines.md)
- [Manipulation](../tasks/manipulation.md) — 密集接触数据属于灵巧操作语境，发布规模不能替代样本级核验。
- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md) — 可作为触觉反馈数据需求的阅读对照；数据字段与标称采样率并不意味可以直接闭环使用。

## 参考来源

- [一手资料与原文核对](../../sources/datasets/health-rank500-413-sharpadex.md)

- [天南具身公园：Sharpa 学术路线](../../sources/blogs/wechat_tiannan_sharpa_academic_route_2026-10-22.md)

## 推荐继续阅读

- [SharpaDex 官方浏览器](https://sharpadex.sharpa.com.cn/viewer/index.html)
