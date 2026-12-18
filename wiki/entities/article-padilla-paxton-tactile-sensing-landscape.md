---
type: entity
project_id: padilla-paxton-tactile-sensing-landscape
status: complete
updated: 2026-12-18
tags: [blog, tactile-sensing, sensor-selection, dexterous-manipulation]
project: https://itcanthink.substack.com/p/tactile-sensing-in-robotics
summary: "Padilla 与 Paxton 从信号、覆盖与速度、寿命与成本出发，比较七类机器人触觉换能路线。"
original: ../../sources/blogs/padilla-paxton-tactile-sensing-landscape.md
sources:
  - ../../sources/blogs/padilla-paxton-tactile-sensing-landscape.md
related:
  - ../overview/hub-tactile.md
  - ../methods/robot-sensor-integration.md
  - ../methods/tactile-impedance-control.md
---

# 机器人触觉传感版图：七种路线的工程取舍 | The Landscape of Tactile Sensing

## 一句话定义

作者把触觉器件按换能原理分成七类，适合从任务所需的接触信息反推配置，而不是选一个对所有任务都最好的传感器。

## 英文缩写速查

- **Taxel**：触觉阵列的感测单元。
- **PVDF**：可用于制作压电薄膜的聚合物。

## 为什么重要

精细装配常先看指尖能否辨边缘；掌内翻转却可能更依赖手指侧面和掌心是否覆盖。任务不同，最值得花成本的信号也不同。

## 核心机制

| 路线 | 能读出什么 | 选型时先问 |
| --- | --- | --- |
| 光学 | 凝胶形变图像，适合辨细小边缘、纹理与局部形状 | 指尖厚度、图像延迟及胶皮磨损能否接受？ |
| 磁感应 | 软皮形变改变磁场，可估计法向力和剪切 | 两指靠近会不会串扰？换皮后是否要重校？ |
| 压阻 | 电阻随压力变化，可做便宜的柔性阵列 | 是否有迟滞、饱和？剪切是不是靠额外结构推算？ |
| 压电 | 形变变化产生电荷，适合初触和滑移振动 | 持续握力是否另有观测？膜和走线寿命是否一样？ |
| 电容 | 电极间距等变化影响电容，可读持续压力 | 弯指本身会不会造成假接触？双手并行时实际刷新多快？ |
| 气压式 | 受压结构把局部载荷传到压力芯片 | 腔体与软材料的机械耦合能否满足定位、响应和覆盖要求？ |
| 声学 | 读接触产生的振动，可用少量传感器覆盖较大结构 | 如何与电机噪声区分？怎样补静态力与定位？ |

```mermaid
flowchart LR
    A["定义要感知的接触事件"] --> B["稳态：位置、法向力、剪切或纹理"]
    A --> C["瞬态：初触、碰撞或滑移"]
    B --> D["按覆盖、分辨率与标定选候选"]
    C --> E["按带宽与事件检出延迟选候选"]
    D --> F["在整手上做任务验收"]
    E --> F
    F --> G["验收更换、磨损和复校成本"]
```

这是阅读原文后整理的选型流程，不是源代码时序。

## 工程实践

1. 先区分单点定位误差、两点可分辨距离、接触力分辨率；它们都可能被供应商写成「分辨率」，数值不能混排。
2. 用实际布线、双手共用总线与目标策略负载，记录传感器到动作生效的延迟，而不是只比单点采样频率。先按[传感器集成](../methods/robot-sensor-integration.md)验证标定和时间戳，再为[触觉阻抗控制](../methods/tactile-impedance-control.md)验收信号噪声与闭环表现。
3. 对早滑和稳握分别验收。作者的 2027 判断是高分辨率指尖配大面积低成本压力覆盖、必要时再加快速振动通道，不是某条路线已经赢得行业共识。

## 局限

这是一篇作者行业综述，不是同一夹具、同一任务和同一标定条件下的七路对打。交互地图可以找候选器件和研究，不代表对厂商成熟度、报价或性能背书。

## 关联页面

- [触觉与力感知知识链](../overview/hub-tactile.md)

## 参考来源

- [作者原文及配套资料归档](../../sources/blogs/padilla-paxton-tactile-sensing-landscape.md)
- [The Robotics Map：厂商](https://roboticsmap.org/tactile)及[研究项目](https://roboticsmap.org/tactile/research)

## 推荐继续阅读

先浏览[研究地图](https://roboticsmap.org/tactile/research)找到与目标任务相近的实现，再回到作者原文核对它所引用的量化口径。
