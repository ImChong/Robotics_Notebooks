---
type: entity
project_id: sabi-nimbus-1
project: https://sabi.com/blog/nimbus-1
tags: [brain-computer-interface, eeg, asic, sensors, analog-front-end, neurotechnology]
status: complete
updated: 2027-01-02
summary: "Sabi Nimbus-1 为非接触 EEG 采集设计的传感 ASIC，作者披露0.5pF输入电容和2–70Hz零间隙0.75µVrms链路噪声，7万传感器是后续目标，不等于实测解码能力。"
original:
  - ../../sources/blogs/sabi-nimbus-1-2026-12.md
sources:
  - ../../sources/blogs/sabi-nimbus-1-2026-12.md
related:
  - ../methods/robot-sensor-integration.md
  - ../methods/ai-benchmark-evaluation.md
  - ./paper-bci2000-schalk-2004.md
  - ./paper-omnieeg-bench.md
  - ./paper-mind-eeg.md
---

# Sabi Nimbus-1｜低输入电容非接触 EEG 传感 ASIC

[官方技术博文](https://sabi.com/blog/nimbus-1) · [ADS1299 官方数据表](https://www.ti.com/lit/ds/symlink/ads1299.pdf#page=9)

## 一句话定义

Nimbus-1 试图通过极低输入电容、低漏电、低噪声的模拟前端减少非接触电容耦合 EEG 的衰减，让穿戴式更密集电极具备信号采集潜力，而不是已经验证的通用思维解码器。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EEG | Electroencephalography | 脑电测量 |
| ASIC | Application-Specific Integrated Circuit | 专用芯片 |
| SNR | Signal-to-Noise Ratio | 信噪比 |
| DRL | Driven Right Leg | 共模反馈相关电路 |
| SPI | Serial Peripheral Interface | 串行数字接口 |
| EMG | Electromyography | 肌电及相关污染 |

## 为什么重要

EEG 研发受到人体信号源、容积传导、传感器噪声、电极密度与接口耦合等多层约束。传统湿电极更密集时带来凝胶桥接与佩戴复杂性；非接触耦合的极小输入电容可减少阻抗负担，但仅此不能保证跨人的复杂意图解码或医疗性能。

## 核心机制

官方披露以电容耦合、低输入电容与护环前端、低漏电和低噪声采样作为密集传感路径。数据带宽和串联能力只是硬件接口指标，后续滤波、空间采样、脑电/肌电分离及跨人任务解码仍需实证。

```mermaid
flowchart TD
    A["头皮电位"] --> B["非接触电容耦合"]
    B --> C["低电容、低漏电模拟前端"]
    C --> D["数字化与 SPI 接口"]
    D --> E["多通道 EEG 数据"]
    E --> F["后续信号质量与独立解码评估"]
```

## 源码运行时序图

不适用：未见公开 ASIC RTL、原理图、GDS、固件或官方可运行实现，上图仅依据官方博文的功能描述。

## 工程实践

用理想分压模型理解输入电容，而不是把模型传递系数当解码率。以直径3cm的平行板空气间隙计算，5mm 耦合约1.252pF，0.5pF输入约保留71.46%电位，20pF输入仅5.89%；与博文图吻合。实际毛发、湿度、运动与生理噪声可改变结果，需要对真实佩戴、频段、功耗、安全及信号质量分别完成验证。不可将技术原型直接用于临床或人身安全决策。

## 评测与结果

| 证据 | 官方值与条件 |
|---|---|
| 输入电容 | 0.5pF，TI ADS1299 为20pF（40倍差） |
| 2–70Hz 链路噪声 | 零间隙约0.75µVrms，5mm空气约5.5µVrms |
| 数字化信号带宽 | 70Hz–8kHz可编程 |
| 串行接口 | SPI，最多256芯片 |
| 头部模型 | 强节律约6–8mm、理想900–2000独立空间通道，非人体实测 |
| 产品路线 | 计划 CES 2027 19传感器演示；70k–100k传感器属后代目标 |

独立本地只复算理想分压图的1、3、5mm数值。文中提到的其他团队高密度 EEG 研究不是 Nimbus 真机结果，也非通用“读心”的证据；零间隙噪声和5mm噪声应分别报告。

## 对比

[BCI2000](./paper-bci2000-schalk-2004.md) 关注信号采集到应用的模块架构；[OmniEEG-Bench](./paper-omnieeg-bench.md) 与 [MIND-EEG](./paper-mind-eeg.md) 关注数据及模型评测。Nimbus-1 是采集硬件方向，不能用输入电容或传感器数代替下游准确率。

## 结论

硬件创新的潜在价值是降低非接触的电容衰减，支持更高密度的采集试验。需要将电路性能、实际 EEG 可测性、空间有效信息维度、跨人解码及实际任务表现逐级验证；7万传感器目标不能当已经实现的独立通道数量。

## 局限与风险

公司技术博文并非芯片完整 datasheet 或同行评议实验；缺少原始波形、完整受试者与环境协议、实测独立解码及医疗认证。人体头部模型忽略肌电和传感器噪声等，芯片原理图、源码、权重未确认公开。作者关于第一代9个月、第二代约4个月的设计周期系公司陈述，不是 AI 因果对照。

## 关联页面

- [机器人传感器接口](../methods/robot-sensor-integration.md)
- [AI 评测](../methods/ai-benchmark-evaluation.md)
- [BCI2000](./paper-bci2000-schalk-2004.md)
- [OmniEEG-Bench](./paper-omnieeg-bench.md)
- [MIND-EEG](./paper-mind-eeg.md)

## 推荐继续阅读

- [高密度 EEG 视觉测量研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC5701165/)
- [高密度 EEG 手指运动解码](https://pmc.ncbi.nlm.nih.gov/articles/PMC9627315/)
- [EEG 信息论分析](https://doi.org/10.1109/JPROC.2016.2615179)

## 参考来源

- [Sabi 原文核对与 TI 规格](../../sources/blogs/sabi-nimbus-1-2026-12.md)
