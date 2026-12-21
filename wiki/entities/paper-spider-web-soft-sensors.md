---
type: entity
project_id: spider-web-soft-sensors
code: https://github.com/slee000/spiderweb-sensor
tags: [paper, tactile, soft-robotics, manipulation]
status: complete
updated: 2026-12-20
summary: "把导电柔性丝打印成不规则蛛网，用少量电极读出整张网的电阻变化，进行触点定位并测试断丝后的性能。"
original:
  - ../../sources/papers/spider_web_soft_sensors_advs_78928.md
sources:
  - ../../sources/repos/spiderweb-sensor.md
  - ../../sources/papers/spider_web_soft_sensors_advs_78928.md
related:
  - ../concepts/tactile-sensing.md
  - ../methods/robot-sensor-integration.md
  - ../tasks/manipulation.md
  - ./paper-biomimetic-skin-sensory-arrangements.md
---

# 蜘蛛网启发的抗损柔性触觉传感 / Spider-Web Inspired Soft Sensor Designs for Robust Information Transfer

## 一句话定义

把导电柔性丝打印成蛛网，让同一次按压在多条电路径留下不同的电阻变化；模型根据这些变化定位触点，而不是给每个触点布一个传感器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| TPU | Thermoplastic Polyurethane | 热塑性聚氨酯，主要原型使用导电复合丝材 |
| MUX | Multiplexer | 切换当前测量的一对电极 |
| GRU | Gated Recurrent Unit | 从电阻变化序列提取特征 |
| RMSE | Root Mean Square Error | 触点坐标回归的均方根误差 |

## 为什么重要

传感结构本身可以让不同位置产生更容易区分的信号。对布线空间有限的软皮肤，这提供了增加传感器数量之外的设计选项。

## 核心原理

Lee 等人在 *Advanced Science* 发表的[论文](https://doi.org/10.1002/advs.78928)比较了方格网、规则极坐标网和从两张真实蛛网照片重建的结构。四种原型使用相同的电极位置，规则基线与第一张蛛网的总丝长相近。七个边缘电极构成 21 个无序配对，两个 MUX 轮流选择电极，参考电阻与 ADC 读取两端电阻。这里的 21 路是**依次扫描的电极对读数**，不是 21 个独立触点，也不是同步并行采样。

在主定位实验中，先对每次按压做起始电阻差分，再重采样到 57 个时间步。GRU 加多头注意力处理这段时序，预测离散触点类别或平面坐标。每位置采 14 次用于训练、6 次用于评估；结果为五次独立训练的平均。

```mermaid
flowchart LR
    A["按压使导电网变形"] --> B["边缘电极对依次扫描"]
    B --> C["电阻按事件起点差分并重采样"]
    C --> D["GRU 与注意力提取时序特征"]
    D --> E["触点分类或平面坐标回归"]
    E --> F["独立评估位置扰动与断丝"]
```

## 评测对比与边界

- **平面定位（图 3–4）：** 两张蛛网在 24 点分类平均 92.1%，施加小范围位置扰动后为 76%；坐标回归在训练过的位置上平均 RMSE 2.0 mm、未训练的扰动位置上 3.7 mm。这是单触点误差，不是两点分辨率。
- **留位置评估（补表 S2）：** 三种留出划分下，蛛网 1 为 95.4%、规则极坐标网 91.7%、蛛网 2 为 84.2%、方格网 69.5%。因此不是每张蛛网都比规则极坐标网泛化得好。该表与图 3 的 24 点任务标签口径不同。
- **断丝（图 6）：** 重建蛛网在多数受测条件下优于规则网；两处损伤叠加位置扰动是例外。结果不等于结构自修复，也不保证任意剪断组合仍可定位。
- **实体演示（图 7）：** 软硅胶抓手按四种物体形状分类；机械臂曲面皮肤分区分类总体 96.6%，含无接触类别；用五个电极的小型指尖原型总体 95.4%，三处损伤后接近 85%。另有颗粒水凝胶样件，不能把各原型的数值互相套用。
- **仿真与实物（图 8–9）：** SOFA 用只承受拉伸的弹簧阻尼网，输入侧向激励，读取节点侧向位移；实物则读取电阻。仿真优化的九参数网打印后略改善受扰单点分类，但累计断丝下比规则极坐标网和天然蛛网原型更不稳。仿真激励的 100 Hz 不是触觉采样或控制频率。

## 公开代码的运行链路

[作者仓库](https://github.com/slee000/spiderweb-sensor)提供 Arduino 采集草稿、Python 分类/回归脚本、CSV 及 MATLAB/SOFA 仿真。下面是按公开入口整理的离线链路，并非已跑通的在线控制器。

```mermaid
sequenceDiagram
    participant MCU as Arduino
    participant ADC as MUX 和 ADS1115
    participant CSV as 实验 CSV
    participant Py as Python Train 和 Test
    MCU->>ADC: 电极对切换后读电压
    ADC-->>MCU: I2C 返回数据
    MCU-->>CSV: 串口记录后整理成实验样本
    CSV->>Py: 读取训练和测试文件
    Py->>Py: 按 57 步和 21 通道切取样本
    Py-->>CSV: 载入自训练权重后写预测结果
```

不要直接把脚本接上机器人。公开采集示例的内层循环允许 `i=7`，但 MUX 映射数组只有 7 项，需要先核对索引边界和串口帧格式。正文写四层 GRU，公开训练和测试模板默认八层，数据及模型路径也需手填。未见独立代码许可证或预训练权重，本次只做静态检查。

## 工程实践

若要做机器人皮肤，优先用同一采集板、探头和载荷曲线对比规则网与蛛网。把跨样件重装、位置扰动、连续断丝、端到端延迟列成独立验收项目；不要只验一张完好的网。暂不能据此宣称具备多点触觉、跨设备免标定或量产耐久性。

## 局限与风险

原型主要验证单点定位、少量损伤和特定安装方式。曲面夹持改变预应变，换材料或重新安装可能需要重新标定。

## 结论

优先把网形当作与材料、电路同等重要的设计参数；仿真筛选后，仍应在同一实体协议下复测累计断丝。

## 关联页面

- [触觉感知](../concepts/tactile-sensing.md)：区分单点定位误差与两点分辨率。
- [机器人传感器集成](../methods/robot-sensor-integration.md)：扫描时序、标定与同步。
- [机器人操作](../tasks/manipulation.md)：抓取后的形状判断与分拣。
- [仿生皮肤的传感器排列](./paper-biomimetic-skin-sensory-arrangements.md)：对比离散受体布局与连续导电网络两种形态设计。

## 参考来源

- [配套代码归档](../../sources/repos/spiderweb-sensor.md)
- [论文、补充材料与开放范围核对](../../sources/papers/spider_web_soft_sensors_advs_78928.md)

## 推荐继续阅读

先对照论文图 6 与图 9，分清天然网的耐损结果和优化网的仿真到实物落差。
