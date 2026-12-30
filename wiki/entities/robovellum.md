---
type: entity
project_id: robovellum
project: https://kane1440.github.io/RoboVellum/
code: https://github.com/Kane1440/RoboVellum
tags: [education, visualization, control, robotics]
status: complete
updated: 2026-12-30
summary: "RoboVellum 用浏览器交互教学模型、独立案例计算与项目验收清单串联八个工程方向，教学示例不等同真机或完整动力学仿真。"
original:
  - ../../sources/repos/robovellum.md
sources:
  - ../../sources/repos/robovellum.md
  - ../../sources/sites/robovellum.md
related:
  - ../methods/pid-control.md
  - ../methods/robot-control-architecture.md
---
# RoboVellum：机器人全栈交互式入门手册

[在线手册](https://kane1440.github.io/RoboVellum/#/paths) · [源码](https://github.com/Kane1440/RoboVellum) · [使用指南](https://github.com/Kane1440/RoboVellum/blob/main/GUIDE.md)

## 一句话定义

一个把机器人知识条目、参数化教学模型、可下载的测算代码和阶段验收清单连在一起的浏览器学习工具。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PID | Proportional Integral Derivative | 反馈控制 |
| LQR | Linear Quadratic Regulator | 线性二次型调节器 |
| FK | Forward Kinematics | 正运动学 |
| IAE | Integral of Absolute Error | 跟踪绝对误差积分 |

## 为什么重要

把调参、图表和可复算的代码结合，适合碎片学习后针对具体工况建立验收标准。

## 核心原理

8 个方向（机械、驱动、感知、控制、软件、导航、AI、具身智能），72 个离线合成算例、72 个动画实验、8 类40款代表性机器人、6条专项路线、8个工程练习。分离课程数据、参数化计算与三维显示，支持基准参数对照及独立脚本/CSV导出。项目创建于2026-12-28，12月30日 Upstar 日榜第5，24h +20、7日+29（榜单时刻00:55 UTC），不是同行评审成果。

## 流程总览

```mermaid
flowchart LR
    A["技术栈或机器人图鉴"] --> B["知识点与工程问题"]
    B --> C["选取参数并保留基准"]
    C --> D["案例求解器和简化动画"]
    D --> E["曲线、表格和导出脚本"]
    E --> F["自评验收清单"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 浏览器用户
    participant A as src/app.js route
    participant L as library.js
    participant C as cases/define.js
    participant R as cases/control.js
    U->>A: 访问 hash 路由或选择案例
    A->>L: 查询知识点 byId
    A->>C: bindCase 使用注册参数
    U->>A: 调整参数
    C->>R: run 函数计算
    R-->>A: 多组结果行
    A-->>U: 图表与验证读数
```

## 工程实践与对比

固定源码执行 PID 例子：Kp=12、Ki=3、5ms 步长下，Kd=3 超调15.142%、调节1.985s，Kd=5 超调7.049%却在6s内未持续达标。说明只筛超调容易选错；增量耗费指标为积分控制强度而非功率测量。有限时域 LQR 8步的 Q=1、R=4，终端 F=0 的最后一步不动作，F=5 增益5/9。5项原始 JS 逻辑断言通过，未运行硬件；工具支持把案例脚本下载后独立检查。

## 局限与风险

源码可见但未找到项目 LICENSE；应先确认授权再复制修改分发，依赖与素材许可独立。人形模型仅简化平衡，不能等同 Isaac Lab 运行的全身接触动力学；学习进度手动勾选，不证明掌握。在线访问统计与离线存储须区分。

## 关联页面

- [PID 控制](../methods/pid-control.md)
- [控制架构](../methods/robot-control-architecture.md)
- [传统控制路线](../../roadmap/depth-classical-control.md)

## 推荐继续阅读

- [官方工程案例入口](https://kane1440.github.io/RoboVellum/#/cases)

## 参考来源

- [源码、指南和测试记录](../../sources/repos/robovellum.md)
- [在线项目归档](../../sources/sites/robovellum.md)
