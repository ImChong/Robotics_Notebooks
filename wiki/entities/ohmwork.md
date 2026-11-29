---
type: entity
tags: [education, electronics, circuit-simulation, pcb, embedded]
status: complete
updated: 2026-11-29
project_id: ohmwork
project: https://ohmwork.linjiejim.com/
code: https://github.com/linjiejim/ohmwork
original:
  - ../../sources/courses/ohmwork-electronics-course.md
sources:
  - ../../sources/courses/ohmwork-electronics-course.md
  - ../../sources/repos/linjiejim-ohmwork.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
  - ./wokwi.md
  - ./kicad.md
summary: "Ohmwork 是中文开源电子电路课程，四阶段、12 章、54 节；用浏览器端参数化小实验呈现公式、波形和电路读数，适合作为机器人 PCB 与传感器接口的入门资源。"
---

# Ohmwork：交互式电子电路学堂｜Interactive Electronics and Circuits Course

## 一句话定义

一个开源中文电路课程站：用可调参数的小实验看清电路规律，再去仿真实际设计或测量实物。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|------|----------|------|
| RC | Resistor–Capacitor | 电阻与电容组合，可用于延时或一阶滤波 |
| ADC | Analog-to-Digital Converter | 将模拟电压转换成数字读数 |
| I²C | Inter-Integrated Circuit | 带数据、时钟两根线的板级总线 |
| PCB | Printed Circuit Board | 印制电路板 |
| MDX | Markdown with JSX | 官方用它把正文和 React 交互组件放在同一课节 |

## 为什么重要

写代码之前，先判断信号在硬件上是否可信。做[机器人传感器接入](../methods/robot-sensor-integration.md)时，可用 RC、ADC 和 I²C 小实验理解带宽、量化和上升沿；进入[机器人状态估计流程](../methods/robot-state-estimation-workflow.md)后，再把这些约束变成实际的采样率、时间同步与噪声检查。Ohmwork 不提供这套系统级验证，它帮助读者理解为什么需要这些检查。

## 核心内容

| 课程阶段 | 学习重点 | 机器人相关用法 |
|----------|---------|---------------|
| 电路基础 | 元件、直流与交流、RC、阻抗 | 手算分压与截止频率，给传感器输入找初始量级 |
| 半导体与模拟 | 二极管、MOSFET、运放、稳压 | 理解电平、信号调理和供电选择 |
| 数字、单片机与传感器 | 数字逻辑、ADC、PWM、UART、SPI、I²C | 看采样和量化；对照时序图定位总线问题 |
| 无线与设计实战 | 射频、原理图、PCB、调试测量 | 识别去耦、回流路径及上电测量点 |

源码课程目录与 54 个 MDX 对应。课程提供图文、交互、练习及配音动画入口；工具箱、符号和术语可独立查阅。以[欧姆定律课](https://ohmwork.linjiejim.com/learn/basics/ohms-law)为例：固定电阻调高电压，伏安曲线斜率不变、工作点沿直线移动；改电阻才改变斜率。

## 流程总览

```mermaid
flowchart LR
    start["从课程目录打开一个概念"] --> example["读模型、单位和适用条件"]
    example --> guess["先手算或预判读数"]
    guess --> input["调一个参数，保持其他量不变"]
    input --> plots["对照公式、曲线、时序或电流读数"]
    plots --> check["做练习并解释误差来源"]
    check --> bench["再去 EDA 或低压限流台架验证设计"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    actor U as 学习者
    participant R as BrowserRouter / App
    participant L as LessonPage
    participant M as lesson-modules / MDX
    participant W as OhmsLawLab / SliderField
    participant S as progress.ts / localStorage
    U->>R: 打开欧姆定律课程深链
    R->>L: 传入 chapterId 与 lessonSlug
    L->>M: 以课节 key 按需导入 MDX
    M-->>L: 渲染正文与实验组件
    U->>W: 修改电压或电阻滑块
    W->>W: 写入 React 状态并计算 I = V / R
    W-->>U: 刷新电流读数和伏安图工作点
    U->>L: 标记完成
    L->>S: setLessonDone 写入本地进度
```

以官方快照 `b49139e` 的路由、课程模块与欧姆定律实验为例。切换设备或浏览器配置不会自动带走本机进度。

## 工程实践

- 从[欧姆定律](https://ohmwork.linjiejim.com/learn/basics/ohms-law)、[RC](https://ohmwork.linjiejim.com/learn/ac-signals/rc-filters)到[I²C](https://ohmwork.linjiejim.com/learn/mcu/i2c)：每次先写下预测，再只变一个量，最后记下公式依赖的模型假设。
- 学习机器人板上采样时，连读[信号调理](https://ohmwork.linjiejim.com/learn/sensors/sensor-basics)与[ADC](https://ohmwork.linjiejim.com/learn/digital/adc-dac)，用实际器件手册检查输入范围、带宽与采样约束。不要用理想模型取代实物链路验证。
- 可以直接访问课程，也可以依官方仓库本地启动 Vite。课程、交互与构建源码均公开，遵循 MIT。

## 与其他工具对比

| 工具 | 适合做什么 |
|------|-----------|
| Ohmwork | 不搭网表，调整预设教学电路的参数，建立直觉 |
| [Wokwi](./wokwi.md) | 连起单片机、外围件与固件，观察可支持的数字行为与时序 |
| [KiCad](./kicad.md) | 画自己板卡的原理图和 PCB，检查规则并输出生产文件 |

## 局限与风险

课程用各实验自己的公式或数值模型，不是可任意编辑拓扑的通用 SPICE 求解器。元件公差、负载影响、寄生参数、温升与 EMI 需要器件资料、工程仿真及测量。不要把教学图直接当成电源或电机驱动板的设计验收依据。

## 关联页面

- [PCB 设计纵深路线 · Stage 0](../../roadmap/depth-pcb-design.md)
- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)
- [机器人状态估计工程流程](../methods/robot-state-estimation-workflow.md)

## 参考来源

- [Ohmwork 官方课程归档](../../sources/courses/ohmwork-electronics-course.md)
- [公开源码与运行入口归档](../../sources/repos/linjiejim-ohmwork.md)

## 推荐继续阅读

- [Ohmwork 在线课程](https://ohmwork.linjiejim.com/)
- [官方课程编写规范](https://github.com/linjiejim/ohmwork/blob/b49139e0311418ed7fa8a91acd6489f73ebf5a0c/docs/AUTHORING.md)
