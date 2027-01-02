---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2027-01-02
arxiv: "2502.10363"
summary: "BeamDojo：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_beamdojo-learning-agile-humanoid-locomotion-on-s.md
sources:
  - ../../sources/papers/humanoid_pnb_beamdojo-learning-agile-humanoid-locomotion-on-s.md
related:
  - ../overview/paper-notebook-category-05-locomotion.md
  - ../overview/humanoid-paper-notebooks-index.md
authors:
  - "Huayi Wang"
  - "Zirui Wang"
  - "Junli Ren"
  - "Qingwei Ben"
  - "Tao Huang"
  - "Weinan Zhang"
  - "Jiangmiao Pang"
institutions: [cuhk, sjtu, hku, shanghai-ai-lab, zju]
---

# BeamDojo

**BeamDojo: Learning Agile Humanoid Locomotion on Sparse Footholds** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：05_Locomotion）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2502.10363v3 作者元数据](https://arxiv.org/abs/2502.10363v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2502.10363v3 同版本原文署名区](https://arxiv.org/html/2502.10363v3)，核对论文标题；明确匹配的已注册机构：Chinese University of Hong Kong、Shanghai Jiao Tong University、University of Hong Kong、Shanghai AI Laboratory、Zhejiang University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

BeamDojo 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在深读笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论；论文方法部分的模块与数据流见下方「流程总览」。

## 流程总览

```mermaid
flowchart TD
    subgraph SIM["仿真训练（双阶段 RL，PPO）"]
        subgraph ST1["Stage 1：软地形动力学约束"]
            F1["在平地 F 上行走<br/>提供本体感觉 + 运动奖励（稠密）"]
            T1["同时输入任务地形 T（如 Stones Everywhere）的高程图<br/>提供 foothold 奖励（稀疏）"]
            M1["踩错只惩罚、不终止"]
        end
        subgraph ST2["Stage 2：硬地形动力学约束"]
            F2["在真实任务地形 T 上微调<br/>Stepping Stones / Balancing Beams"]
            M2["踩错立即终止"]
        end
        ST1 -->|"继续训练"| ST2
        DC["Double Critic<br/>V1：稠密运动奖励；V2：稀疏 foothold 奖励<br/>分别 GAE，归一化后加权合成优势"]
        DC -.-> ST1
        DC -.-> ST2
        FR["Foothold 奖励<br/>足部采样点落在安全区（石头 / 横梁）的比例"] -.-> T1
        CUR["地形课程<br/>连续 3 次穿越成功则升级难度"] -.-> ST2
        DR["域随机化 + 高程图噪声<br/>垂直测量 / 地图旋转 / 落脚点扩展 / 地图重复"] -.-> ST1
    end
    SIM --> POL["Actor 策略<br/>输入：指令 + 本体感觉 + 15×15 高程图 + 上一动作<br/>输出：12 个下肢关节目标位置"]
    subgraph DEP["真机部署（Unitree G1）"]
        LID["Livox Mid-360 LiDAR + IMU"] --> FL["FAST-LIO 里程计"]
        FL --> EM["robot-centric elevation mapping<br/>高程图 10 Hz"]
    end
    EM --> POL
    POL --> PD["PD 控制器 500 Hz<br/>策略频率 50 Hz"]
```

图依据：论文 Fig.3 Overview、§IV-A Foothold Reward、§IV-B Double Critic、§IV-C Two-Stage RL、§IV-D Training in Simulation、§IV-E Real-world Deployment。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 05_Locomotion |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/05_Locomotion/beamdojo-learning-agile-humanoid-locomotion-on-s` |
| arXiv | <https://arxiv.org/abs/2502.10363> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页是 BeamDojo 的待读条目实体，只登记了它在阅读计划中的位置，尚不构成对其稀疏落足点方案的评价。**

- 现状：列入 Paper Notebooks 的 **PROGRESS.md 待深读** 清单，分类 05_Locomotion，深读笔记尚未撰写。
- 因此本页 **不含任何量化结论**：benchmark、消融与实机指标待笔记完成后补充。
- 可用之处只有检索：经 [分类页](../overview/paper-notebook-category-05-locomotion.md) 与 [总索引](../overview/humanoid-paper-notebooks-index.md) 交叉定位，原文入口为 arXiv 2502.10363。

## 与其他工作对比

- 与 [paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。
- [PPO](../methods/ppo.md) — 延伸阅读，了解策略更新的目标与约束。

## 关联页面

- 分类页：[paper-notebook-category-05-locomotion](../overview/paper-notebook-category-05-locomotion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_beamdojo-learning-agile-humanoid-locomotion-on-s.md](../../sources/papers/humanoid_pnb_beamdojo-learning-agile-humanoid-locomotion-on-s.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2502.10363>
- [arXiv PDF](https://arxiv.org/pdf/2502.10363)：已通读方法部分（实验与附录以略读为准）：§III 问题表述、§IV Methods（A–E）

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
