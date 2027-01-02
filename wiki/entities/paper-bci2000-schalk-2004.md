---
type: entity
project_id: bci2000-schalk-2004
doi: "10.1109/TBME.2004.827072"
venue: "IEEE Transactions on Biomedical Engineering"
project: https://www.bci2000.org/
tags: [paper, brain-computer-interface, eeg, real-time, university-of-tubingen, university-of-trento]
status: complete
updated: 2026-12-29
summary: "BCI2000 通用脑机接口将信号采集、处理、用户应用及实验控制分开，并用采集时钟和可重放记录实现系统化比较。"
original:
  - ../../sources/papers/bci2000-schalk-2004.md
sources:
  - ../../sources/papers/bci2000-schalk-2004.md
  - ../../sources/sites/bci2000-official-docs.md
related:
  - ./sabi-nimbus-1.md
  - ../methods/robot-sensor-integration.md
  - ../methods/robot-state-estimation-workflow.md
  - ../tasks/teleoperation.md
  - ./paper-bci-competition-iv-tangermann-2012.md
---

# BCI2000（2004）：通用脑机接口模块架构

## 一句话定义

以通用通信协议连接信号源、信号处理、应用和实验控制四模块，让脑信号处理方式与输出设备可以分别开发和对照实验。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| BCI | Brain-Computer Interface | 脑活动到设备交互接口 |
| EEG | Electroencephalography | 脑电信号 |
| ECoG | Electrocorticography | 皮层脑电 |
| SCP | Slow Cortical Potential | 慢皮层电位 |
| P300 | P300 Event-Related Potential | 约300 ms出现的诱发电位成分 |

## 核心信息

| 维度 | 内容 |
|---|---|
| 作者 | Gerwin Schalk、Dennis J. McFarland、Thilo Hinterberger、Niels Birbaumer、Jonathan R. Wolpaw |
| 机构 | Wadsworth Center（纽约州卫生部）、图宾根大学、特伦托大学、纽约州立大学 Albany |
| 原文 | [IEEE TBME 51(6),1034–1043](https://doi.org/10.1109/TBME.2004.827072)，2004-06 |
| 当前软件 | 官方文档 GPL 源码和二进制需要用户账号及同意许可，实际入口本次 401 |

## 为什么重要

对脑机接口不是只选分类器就够了。采样时钟、反馈与事件同步、记录数据能否离线重建，都影响实验结论。通用模块结构降低更换一件采集/处理模块的成本，也让时延测量与功能验证可以分开。

## 核心机制与流程总览

```mermaid
flowchart LR
  O["Operator 配置参数和启停"] --> S["Source 原始数据与事件记录"]
  S --> P["Signal Processing 特征与指令"]
  P --> A["User Application 输出与反馈"]
  A --> S
  A --> O
```

- Source 每次取得整个数据块才触发处理周期，形成系统时钟，并存储实验参数、事件与信号。处理模块串联可替换算子，例如空间滤波、AR 谱、线性分类、归一化。
- 应用将特征控制信号变成游标、拼写或反馈；Operator 负责参数配置与监视。TCP/IP协议传输信号与事件标志。
- 互换不是无条件：P300 依赖可诱发反应的刺激，某些自适应处理依赖反馈形式。

## 实验与评测

论文 Table I：两台 2004 年前后 PC，在16/64路160 Hz EEG以及16路25 kHz spike 检测条件下，作者汇报平均 output latency 15.11 ms、latency jitter 0.75 ms，系统时钟 jitter 4.31 ms；平均CPU负载≤59%。其中延时定义是数据块采集完成至反映该块的输出，不是电极信号出现至机器人末端动作。

Fig.4：感觉运动节律控制游标（78人多 session）、SCP 游标（例图每类280 trials 均值）、P300 拼写（15刺激平均）可在线实现。结果不是单一准确率，也不保证同方法在当前环境实时运行。

## 与其他工作对比

[BCI Competition IV](./paper-bci-competition-iv-tangermann-2012.md) 以开放数据协议评测因果解码；BCI2000 是可更换模块的整个在线采集与实验平台。离线比赛排名与闭环表现不应混用。

## 工程实践

先验证数据块间隔、事件与原始信号时间戳一致，再独立测量处理和输出的延时分布。脑信号输出到机器人需要设命令门控和独立安全控制；软件延时不直接决定执行器控制频率。官方源码说明包含 SVN tags/releases/current 与 src/core、src/contrib、src/shared，当前 HEAD 请求需认证。

**源码运行时序图不适用：** 官方源码访问为 GPL+注册许可，稳定 SVN 入口与源码压缩包本次 HTTP 401；没有读取或运行源码。上方只是论文 Fig.2 四模块架构示意，不是现代源码运行时序。

## 结论

**BCI 平台要验证整条采集、解码、反馈与记录链，而不是把分类性能当系统性能。**

1. 先确定采样时钟及 block 延时口径。
2. 记录原始信号与事件，确保可重放。
3. 对历史硬件与当前软件分开验收。
4. 检查输出安全边界后才连接执行器。

## 局限与风险

论文面向研究平台，未给硬实时上界或现代机器人实验。当前许可证与访问方式按官方文档判断；未通过认证、下载、编译、试跑，不能声称源码复现或硬件可用；商用分发需另外核对GPL及依赖许可。

## 关联页面

- [Sabi Nimbus-1](./sabi-nimbus-1.md) — 非接触 EEG 的采集端证据和数据/解码边界。

- [传感器接口](../methods/robot-sensor-integration.md)
- [机器人状态估计工作流](../methods/robot-state-estimation-workflow.md)
- [遥操作](../tasks/teleoperation.md)
- [BCI Competition IV](./paper-bci-competition-iv-tangermann-2012.md)

## 参考来源

- [2004年原文归档](../../sources/papers/bci2000-schalk-2004.md)
- [当前官方源码、许可访问核查](../../sources/sites/bci2000-official-docs.md)

## 推荐继续阅读

- [BCI2000 官方 Wiki](https://www.bci2000.org/)
