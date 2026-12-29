---
type: entity
project_id: bci-competition-iv-tangermann-2012
doi: "10.3389/fnins.2012.00055"
venue: "Frontiers in Neuroscience"
project: https://www.bbci.de/competition/iv/
tags: [paper, eeg, brain-computer-interface, benchmark, korea-university, uni-freiburg, university-of-tubingen, university-of-trento, ucsd, epfl, imperial-college, uw, ucl]
status: complete
updated: 2026-12-29
summary: "BCI Competition IV 用不同脑信号、跨会话与连续因果解码任务评估算法；公开数据不是实际闭环 BCI 成功率。"
original:
  - ../../sources/papers/bci-competition-iv-tangermann-2012.md
sources:
  - ../../sources/papers/bci-competition-iv-tangermann-2012.md
  - ../../sources/sites/bci-competition-iv-official.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/robot-sensor-integration.md
  - ./paper-bci2000-schalk-2004.md
  - ./paper-eeg-smr-variability-saha-2020.md
---

# BCI Competition IV（2012）：脑机接口经典评测协议

## 一句话定义

对 2008 年第四届 BCI 竞赛五套数据（1、2a、2b、3、4）的技术回顾：强调连续因果解码、无控制状态、跨会话迁移与不同脑信号的评估边界。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| EEG | Electroencephalography | 头皮脑电 |
| MEG | Magnetoencephalography | 脑磁 |
| ECoG | Electrocorticography | 皮层脑电 |
| EOG | Electrooculography | 眼电 |
| CSP | Common Spatial Pattern | 共同空间模式 |
| MSE | Mean Squared Error | 均方误差 |
| GDF | General Data Format | 生理信号文件格式 |

## 核心信息

| 维度 | 内容 |
|---|---|
| 作者 | Michael Tangermann 等18位作者 |
| 机构 | 柏林工业大学、高丽大学、弗莱堡大学、图宾根大学、特伦托大学、格拉茨工业大学、加州大学圣地亚哥分校、洛桑联邦理工学院、帝国理工学院、华盛顿大学、伦敦大学学院、Wadsworth Center 等（完整名单见原文归档） |
| 版本 | [Frontiers Neurosci. 6:55](https://doi.org/10.3389/fnins.2012.00055)，2012-07-13；比赛为2008年 |
| 数据 | [官方赛事与下载入口](https://www.bbci.de/competition/iv/) |

## 为什么重要

BCI 从实验室分类走向机器人交互时，用户不一定有控制意图，且今天与昨天的脑电分布不同。只在独立有 cue 的窗口做分类不能检验连续异步控制或错误触发。

## 核心机制与流程总览

```mermaid
flowchart LR
  A["标注 calibration 数据"] --> B["只在训练验证集设计算法"]
  B --> C["冻结算法与超参数"]
  D["独立无标签 test 数据"] --> C
  C --> E["逐时因果输出"]
  E --> F["按任务指标评估"]
```

竞赛时隐藏 test 标签，虽一次提供测试信号，仍要求因果处理。2a/2b 的眼电通道只用于伪迹处理，不得作为分类特征。现今真值已公开，切勿使用测试标签选择参数；不能将现代反复调参成绩与原比赛盲测直接比较。

## 实验与评测

| 数据 | 输入及协议 | 原竞赛最高结果 |
|---|---|---|
| 1 | 4人真实、3组人工数据；两类 MI 加无控制，连续无 cue；正文59 EEG测点，1000/100 Hz版本 | 真实数据 MSE 0.382（恒0约0.5） |
| 2a | 9人2天各288 trials；4级 MI，22 EEG+3 EOG，250 Hz | kappa 0.57 |
| 2b | 9人5 sessions；前3训后2测，左右手MI，3 bipolar EEG+3 EOG，250 Hz | kappa 0.60（赢家2 s预处理延迟） |
| 3 | 2人实动右腕四方向，10 MEG sensors，处理400 Hz；每人160训练试次 | 平均准确率46.9% |
| 4 | 3位临床监测患者，ECoG 62/48/64 channels，同步手套手指屈曲，1 kHz；前2/3训练后1/3测试 | 相关系数 r=0.46 |

各指标不可直接横比。2a/2b 随机 chance kappa=0；4 虽提交5指预测，只评4指，因此均值跨12个相关系数。第3组论文事后额外低通 RLDA 对照达62%，不同于原盲赛得分。2b 作者明确提示2 s延迟限制闭环。

## 与其他工作对比

[BCI2000](./paper-bci2000-schalk-2004.md) 是通用在线平台，比赛 Data 4 曾利用它同步采集 ECoG 与手指屈曲。[跨会话变异综述](./paper-eeg-smr-variability-saha-2020.md) 则解释为什么2b是跨日挑战。这里仅检验数据分析与解码，不证明机器人运动控制质量。

## 工程实践

使用 Appendix A.1/A.2 提供的 GDF 文件和事件码再现训练/测试划分。保留 A04T 的短EOG块与 B0102T/B0504E 的缺失EOG块，不把缺失通道直接当零。训练阶段冻结特征、归一化、筛选及超参数；在线仿真评估无控制误触发和端到端延时。官方数据入口已核验，未下载全量包及重跑获胜算法。

## 结论

**评测协议把“识别了什么”与“多快、何时、安全地控制”区分开，特别注意因果性和跨会话分布变化。**

1. 采用对应的 MSE、kappa、accuracy 或 r，勿换算混比。
2. 分离有控制与无控制误触发。
3. 独立 session 及受试者留出验证，避免未来样本泄漏。
4. 2 s延迟必须与分类指标一起报告。
5. 离线 benchmark 结果不能替代真机闭环实验。

## 局限与风险

老数据小规模且模态不统一，部分神经记录来自临床监测，不能推断普遍人群表现。原比赛数据已公开真值，必须自行设置独立验收；未重跑算法，未验证全部数据包与许可。原文是评测回顾，不是新的解码模型。

## 关联页面

- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [传感器接口](../methods/robot-sensor-integration.md)
- [BCI2000](./paper-bci2000-schalk-2004.md)
- [脑电感觉运动节律变异](./paper-eeg-smr-variability-saha-2020.md)

## 参考来源

- [论文归档](../../sources/papers/bci-competition-iv-tangermann-2012.md)
- [赛事官方入口归档](../../sources/sites/bci-competition-iv-official.md)

## 推荐继续阅读

- [BCI Competition IV 官方数据](https://www.bbci.de/competition/iv/)
