---
type: entity
project_id: jop-vln
arxiv: "2607.13461"
project: https://qingrongh.github.io/JOP-VLN/
venue: "IROS 2026"
date: 2026-07-15
updated: 2026-12-21
status: complete
tags: [paper, navigation, vln, imitation-learning, dagger, grpo, jd]
summary: "京东 JOP-VLN 用专家重标偏航后的动作，让当前策略在高不确定性样本上探索。R2R 未见场景成功率达 69.9%，Go2 实景测试需逐场景微调。"
original:
  - ../../sources/papers/jop-vln-arxiv-2607-13461.md
sources:
  - ../../sources/papers/jop-vln-arxiv-2607-13461.md
  - ../../sources/sites/jop-vln.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/dagger.md
  - ../methods/grpo.md
  - ./paper-dual-anchoring.md
  - ./joyai.md
---

# JOP-VLN：让导航策略学会偏航后纠错

## 一句话定义

JOP-VLN 让导航模型从专家标注中学习走错后如何恢复，再用当前策略生成多个候选动作，在模型最拿不准的状态上比较哪种走法更好。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLN | Vision-and-Language Navigation | 根据视觉观测和语言指令导航 |
| IL | Imitation Learning | 模仿专家给出的动作 |
| DAgger | Dataset Aggregation | 在策略实际访问的状态上补充专家标签 |
| GRPO | Group Relative Policy Optimization | 按同一输入下多份候选回答的相对奖励更新策略 |
| SR | Success Rate | 成功完成导航的比例 |
| SPL | Success weighted by Path Length | 按路径效率加权的成功率 |

## 为什么重要

如果机器人错过了指令里的第一扇门，标准示范中很可能没有此时的视角。训练时要解决两个问题。第一，如何得到走偏以后仍然正确的动作标签？第二，在专家动作已知时，哪些状态还值得花算力让模型探索？JOP-VLN 分别用专家重标和动作预测的不确定性来处理。

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | Joint On-and-Off Policy Learning for Vision-and-Language Navigation |
| 作者 | Qingrong He、Lin Zhao、Kevin Zheng、Liang Lin |
| 机构 | 京东探索研究院（Joy Future Academy） |
| 版本 | [arXiv:2607.13461v1](https://arxiv.org/abs/2607.13461v1)，2026-07-15 提交，作者注明 IROS 2026 接收 |
| 输入与输出 | Qwen3-VL-8B-Instruct 读取语言指令、从远期历史均匀抽取的图像，以及近期交替出现的图像与动作。一次输出最多 4 个离散动作，可前进、左转、右转或停止。 |

## 核心机制与流程总览

```mermaid
flowchart TD
  A["专家动作与导航视频"] --> B["阶段一：预测动作、从视频生成指令"]
  B --> C["阶段二：策略行走，偏离过远时专家接管"]
  C --> D["回放所有访问状态，重标动作块并做模仿学习"]
  D --> E["阶段三：再次采集，记录预测熵和专家纠正"]
  E --> F["高熵样本：当前策略生成候选并用 GRPO 比较"]
  E --> G["纠错占比高的轨迹优先做专家模仿"]
  F --> H["CHORD 动态加权更新导航策略"]
  G --> H
  H --> I["根据指令和观测历史输出动作块"]
```

第二阶段区分**谁在执行**和**谁提供标签**。采集时主要让模型自己走，偏离参考路径超过阈值才由专家接管。训练前要回放全部访问状态，即使某一步由模型执行，也重新获取该状态的专家动作。

第三阶段的两路训练使用同一轮采集的轨迹，但选样标准不同。

- **同策略探索（on-policy）**选熵最高的 20% 样本。当前策略为每个样本生成 8 个候选回答，按格式、动作完全匹配、位姿变化向量的余弦相似度和位移误差评分。
- **异策略模仿（off-policy）**使用先前采集并由专家标注的动作。按专家纠正的动作词元占比从高到低排序，让过去犯错多的轨迹先参与训练。

CHORD 将两项损失联合优化，前 200 步把模仿项权重从 0.5 余弦衰减到 0.05，此后维持不变。

## 源码运行时序图

**不适用**。截至 2026-12-21，[项目页](https://qingrongh.github.io/JOP-VLN/) 对应的[公开仓库](https://github.com/QingrongH/JOP-VLN/tree/e8ce58d4347f5f14f6657b663b5ba82688294f04/docs) 只提供静态网页、图和演示视频。未找到官方训练或部署程序、模型权重及团队生成的训练数据入口。

## 工程实践

- 分开统计**轨迹**和**训练样本**。第二阶段新合成 1.13 万条轨迹，混入既有数据后共 45.33 万个训练样本。第三阶段另采 7,400 条轨迹，取 3.33 万个样本供 GRPO、3 万个供模仿。
- 验证奖励方向。论文式 (4) 给出的是归一化位移误差，预测越接近专家，数值越小。文中没有列出四项合并的完整公式，复现时应先用相同与反向位移检查总奖励的符号。
- 单独测通信耗时。Go2 用 RealSense D435i 采集彩色图像，经 Wi-Fi 发送到 L40S 工作站。作者报告每个动作块平均推理 0.3 秒、通信延迟 1.2 秒。即使一块包含 4 个动作，也只有一次新观测反馈。

## 实验与评测

原文表 I 使用 Habitat 中的 Matterport3D 场景。下表只列使用单视角彩色图像的两种方法，均在连续环境的未见场景验证集（VLN-CE Val-Unseen）评测。

| 方法 | R2R SR（%） | R2R SPL（%） | RxR SR（%） | RxR SPL（%） |
|---|---:|---:|---:|---:|
| CorrectNav | 65.1 | 62.3 | 69.3 | 63.3 |
| JOP-VLN | 69.9 | 64.9 | 68.0 | 59.3 |

## 与其他工作对比

相比 CorrectNav，JOP-VLN 的 R2R 成功率高 4.8 个百分点，RxR 成功率低 1.3 个百分点。要判断差异来自哪个训练步骤，更有用的是表 II 的 R2R 消融。

| 保持前序阶段，改变训练方式 | SR（%） | SPL（%） |
|---|---:|---:|
| 第一阶段，动作预测与轨迹摘要 | 49.9 | 44.4 |
| 加入第二阶段 DAgger 重标与模仿 | 64.4 | 57.1 |
| 第三阶段只做模仿 | 68.1 | 60.7 |
| 第三阶段只做 GRPO | 67.5 | 62.8 |
| 第三阶段联合训练 | 68.7 | 63.7 |
| 第三阶段联合训练并优先学习纠错轨迹 | 69.9 | 64.9 |

## 结论

在 R2R 消融中，补齐偏航状态的专家监督带来最大的阶段性增幅，联合训练进一步提高了路径效率。

- 先验证第二阶段的重标与数据混合。该阶段使 SR 上升 14.5 个百分点，表 II 未单独分离增加数据量和重标策略的贡献。
- 评估第三阶段时同时记录 SR 和 SPL。单用 GRPO 比继续模仿少 0.6 个百分点的 SR，却多 2.1 个百分点的 SPL。
- 在相同联合训练框架下另测纠错排序。表 II 最后两行的 SR 和 SPL 各提升 1.2 个百分点，不能由此推出高熵筛选的独立收益。

## 局限与风险

Go2 在室外花园和室内办公区分别用 10 条本地轨迹微调后才测试。论文图 6 给出定性示例，缺少可与仿真表格并列的真实环境总体成功率。长指令中多个相似门口可能导致误入、提前停止或绕路。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md) 与[导航纵深路线 Stage 4](../../roadmap/depth-navigation.md)解释连续环境中的指令跟随和路径评测。
- [DAgger](../methods/dagger.md) 解释为什么需要给学习者实际访问的状态补标签。
- [GRPO](../methods/grpo.md) 解释同组候选奖励相近时训练信号为何减弱。
- [Dual-Anchoring](./paper-dual-anchoring.md) 从另一角度处理走偏问题，用指令进度和地标记忆监督导航状态。
- [京东 JoyAI 具身智能团队](./joyai.md) 收录同一团队的研究路线。

## 参考来源

- [JOP-VLN 论文原文与实验核对](../../sources/papers/jop-vln-arxiv-2607-13461.md)
- [作者项目页与同名仓库核查](../../sources/sites/jop-vln.md)

## 推荐继续阅读

- [论文全文 §IV–V](https://arxiv.org/html/2607.13461v1) 中的图 4、式 (8) 与表 II 可对照阅读，分别回答如何选样、如何加权和怎样衡量收益。
