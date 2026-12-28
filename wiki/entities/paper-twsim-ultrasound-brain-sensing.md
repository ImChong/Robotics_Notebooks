---
type: entity
project_id: twsim-ultrasound-brain-sensing
arxiv: "2612.37103"
code: https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator
repository_owner: adamcohenhillel
tags: [paper, ultrasound, bci, signal-processing, simulation, medical-robotics, open-source]
status: complete
updated: 2026-12-28
summary: "twsim 用 CT 派生的流体声学场与阵元回波模拟可穿戴超声脑感知；完整接收器在 20 个开发模型上的五秒平均检测率未达到 80% 目标，无人体端到端验证。"
related:
  - ../methods/engineering-simulation-workflow.md
  - ../methods/generative-world-models.md
  - ./paper-femoral-vein-compressibility-sim.md
  - ./paper-sonoworld.md
original:
  - ../../sources/papers/twsim-ultrasound-brain-sensing-arxiv-2612-37103.md
sources:
  - ../../sources/papers/twsim-ultrasound-brain-sensing-arxiv-2612-37103.md
  - ../../sources/repos/adamcohenhillel-twsim.md
---

# twsim：透过颅骨模拟超声脑感知 / Simulating Ultrasound Brain Sensing Through the Human Skull

[论文 HTML v1](https://arxiv.org/html/2612.37103v1) · [PDF](https://arxiv.org/pdf/2612.37103v1) · [官方代码及复现](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator)

## 一句话定义

用预计算的三维声学场和阵元回波复用模拟采集，在相同信号上测试超声接收算法是否分辨局部血回波功率变化与背景运动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| BCI | Brain-Computer Interface | 脑机接口；仅测试感知链 |
| fUS | Functional Ultrasound | 血流相关回波间接观测脑活动 |
| CT | Computed Tomography | 解剖声学模型输入 |
| ADC | Analog-to-Digital Converter | 阵元信号采样与量化 |
| RF | Radio Frequency | 波束形成前高频接收信号 |
| SVD | Singular Value Decomposition | 背景回波子空间提取 |

## 为什么重要

空间分辨率和任务判断可靠性并不等价，运动导致的背景回波变化可以模仿目标变化。与机器人传感器虚拟验证相通：在同一输入上分别测目标保留与运动误报。此方法是仿真选型工具，不是脑机接口或机器人真机演示。

| 项目 | 内容 |
|---|---|
| 机构 | 独立研究者（Independent researcher），Adam Cohen Hillel |
| 论文 | 2026-12-22，13 页 |
| 评测 | H1 公开 CT + 19 个 SynthRAD2023 CT/MRI 开发头模型；另有平板流体/弹性对照 |
| 开源 | MIT 软件、H1 缓存、各头统计表、平板合成分数；无原始 CT/MRI、完整三维声场、研究原始剪辑或 k-Wave 外部求解器 |

## 核心原理

三维声传播按水、脂肪、肌肉、脑组织、骨五类材料建立流体近似，保存发射压力幅值与逐阵元头减水参考回波。局部散射返回以近似直线路径与透射系数建模，合成血与组织相位，叠加运动和电子噪声后逐阵元量化，才执行波束形成。独立校准背景子空间，在相同 ADC 样本上比较四种接收法。

```mermaid
flowchart TD
    A["CT 派生介质及采集几何"] --> B["k-Wave 三维传播和水参考"]
    B --> C["缓存发射幅值、背景回波和接收模板"]
    D["预设局部血回波、组织和背景运动"] --> E["构造阵元模拟信号"]
    C --> E
    E --> F["电子噪声和 ADC 量化"]
    F --> G["四种接收权重与多普勒滤波"]
    G --> H["五段基线 + 五段响应的置换判定"]
    H --> I["检测率、假警率和目标功率保留"]
    C --> J["独立校准记录"]
    J --> G
```

接收器采用 12–24 Hz 窄带基线、正则化空间逆滤波、四个背景回波模态的校准去除，或校准后再逆滤波。每次检测由十段各 0.5 s 的独立剪辑拼成，五对五分配共 252 种，尾部排名 ≤5 判为增大；在可交换性假设下假警上限约 1.984%，运动改变时该保证失效。4096 个重叠抽样组合不能当独立受试者。

## 源码运行时序图

以下为锁定源码中 examples/temple_replay.py 的 H1 回放，而非全波求解或真机部署流程。

```mermaid
sequenceDiagram
    autonumber
    participant X as temple_replay.py
    participant R as receiver.py
    participant I as isolation.py
    participant D as detection.py
    participant S as detection_stats.py
    participant C as rates.csv
    X->>R: load H1 NPZ
    R-->>X: Shot and phase_bank
    X->>I: calibration()
    I->>D: sweep separate records
    D-->>I: digitized calibration samples
    X->>I: design() then pack()
    I-->>X: fixed receiver weights
    loop seeds and three motion levels
        X->>R: dynamics()
        R-->>X: delay, tissue, blood
        X->>I: replay()
        I->>D: sweep on identical noise
        D-->>I: quantized beamformed IQ
        I-->>X: filtered scores
    end
    X->>S: samples() and curves()
    S-->>X: permutation decision rates
    X->>C: verify archived H1 rates
```

## 关键实验：运动干扰比局部血回波变化强

| 条件（20 个开发模型等权均值） | 基线 | 空间逆滤波 | 校准 | 二者结合 |
|---|---:|---:|---:|---:|
| 运动 0.30→0.45 mm/s RMS，血功率不变（假警） | 38.06% | 48.14% | 5.31% | 5.57% |
| 稳态 0.45 mm/s、目标回波功率翻倍（检测） | 10.41% | 8.80% | 15.39% | 17.02% |

- 空间逆滤波提高目标血功率贡献中位数 49.30%→64.21%，却增加运动假警 10.08 个百分点。校准使假警降低 32.75 个百分点，仍超过设计目标 2.275%。
- 加速至 1.00 mm/s 时单独校准仍有 99.23% 假警；反向减速会使目标真变化难以检测。
- 稳态 +10% 回波功率，完整接收器检测接近假警率。完整接收器均未达到五秒 80% 平均检测目标；仅四个纯血散射点的诊断曲线不是完整接收器结果。
- 额外固定 4 mm 偏心平板重复实验校准后保留目标增益仅 16.01%（流体）和 4.43%（弹性），ADC 量化可反转功率变化方向，不可据此推广曲面颅骨。

## 与其他工作对比

[股静脉压缩仿真](./paper-femoral-vein-compressibility-sim.md) 检验可变形组织力学与仿体；[SonoWorld](./paper-sonoworld.md) 由探头位姿条件生成超声视频。twsim 直接模拟阵元物理信号与接收器，用于独立控制、可重放干扰，未学习人体观测的生成分布；与 [生成式世界模型](../methods/generative-world-models.md) 的训练数据、输出和验证准则不同。

## 结论

twsim 的价值是将传播、硬件量化和信号判定分层检验，并揭示空间隔离改善可能伴随检测退化。

- 同时使用目标变化和仅运动变化的配对控制。
- 比较滤波时检查目标增益保留，不能仅优化假警率。
- 测量运动增大、减小及超出校准范围的变化。
- 固定种子回放不等于人体效能，独立真实测量仍不可缺。

## 工程实践

H1 示例复用约 11.1 MiB 数值文件在 CPU 运行，无需外部 CT 或波动求解器。本次原仓库 15 个 unittest 全过，H1 140 项回放全部计算完成，但当前 NumPy 2.3.5 / SciPy 1.17.0 环境中 verify() 最大绝对率差 1.171875 个百分点，超过作者 1/4096 容差，切换到官方固定依赖后最大率差不变，不能声称完整回归通过；运动上涨基线/校准的 69.702%/2.441% 仍与作者方向一致。改变传播几何需外部 k-Wave 和合法 CT；仅换接收器可复用同一缓存。未执行新 CT 全波求解或人体实验，不提供人体使用指引或安全剂量结论。

## 局限与风险

- 骨按流体近似、无独立脑脊液层、接收路径近似、散射和运动人为规定。论文实测水听器声场对照压力和焦域误差未达目标；没有运动人颅骨完整实测链。
- +10% **血回波功率**并非血量增加 10%，更不是脑活动强度。未重建个体血管、未推断神经活动或解码语音。
- 20 个开发模型、一次组织图与延迟屏、独立剪辑缺乏生理时序，校准和测试使用同类运动模式。曲线不可外推人体概率或临床指标。
- 软件与数据许可分开。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：比较生成式观测与物理前向模拟的假设。

- [工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)
- [股静脉压缩仿真](./paper-femoral-vein-compressibility-sim.md)：医疗机器人相关的组织力学和仿体验证，任务不同。
- [SonoWorld](./paper-sonoworld.md)：超声视频世界模型，生成图像而非阵元物理接收器。

## 参考来源

- [论文核读](../../sources/papers/twsim-ultrasound-brain-sensing-arxiv-2612-37103.md)
- [源码与数据许可核验](../../sources/repos/adamcohenhillel-twsim.md)

## 推荐继续阅读

- [官方结果表说明](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/blob/4498679bc63220e4e4fc4b6b59bc8586e99b3bec/docs/results.md)
- [平板模型及 ADC 对照](https://github.com/adamcohenhillel/ultrasound-brain-sensing-simulator/blob/4498679bc63220e4e4fc4b6b59bc8586e99b3bec/docs/shear.md)
