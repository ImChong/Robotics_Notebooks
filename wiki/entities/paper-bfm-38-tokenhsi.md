---
type: entity
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, nus]
status: complete
updated: 2027-01-02
arxiv: "2503.19901"
venue: "2025 · CVPR"
code: https://github.com/liangpan99/TokenHSI
summary: "人-场景交互 task token 化；坐下/跨越等是结构化事件。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-05-hierarchical-control.md
  - ./paper-coins-compositional-human-scene-interaction.md
  - ./paper-lucid.md
sources:
  - ../../sources/papers/bfm_awesome_tokenhsi_arxiv_2503_19901.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
  - ../../sources/papers/lucid_arxiv_2608_07746.md
original: ../../sources/papers/bfm_awesome_tokenhsi_arxiv_2503_19901.md
authors:
  - "Liang Pan"
  - "Zeshi Yang"
  - "Zhiyang Dou"
  - "Wenjia Wang"
  - "Buzhen Huang"
  - "Bo Dai"
  - "Taku Komura"
  - "Jingbo Wang"
---

# Tokenhsi

**Tokenhsi** 收录于 [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) **第 38/41** 篇，归类为 **05 Hierarchical control**（2025 · CVPR）。

> 署名核对（2027-01-02）：[arXiv:2503.19901v2 作者元数据](https://arxiv.org/abs/2503.19901v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

人-场景交互 task token 化；坐下/跨越等是结构化事件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 人-场景交互 task token 化；坐下/跨越等是结构化事件。
- 在 [BFM 41 篇技术地图](../overview/bfm-41-papers-technology-map.md) 中属于 **05 Hierarchical control**（#38/41）。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["阶段一：基础技能学习（flat ground 多任务环境）"]
        ENV["多任务环境<br/>按概率分配任务：跟随 10% / 坐 / 攀爬 / 搬运 各 30%"] --> TOK["任务 Tokenizer Tf、Ts、Tm、Tc<br/>+ 本体感觉 Tokenizer Tprop（各 MLP，输出 64 维）"]
        ENV --> LBL["one-hot 任务标签 lt"]
        TOK --> ENC["Transformer Encoder φ<br/>自注意力融合 + 可学习输出 token e"]
        LBL -->|"作为 attention mask，屏蔽非目标任务 token"| ENC
        ENC --> HEAD["Action Head H（MLP）"]
        HEAD --> ACT["动作 at：PD 控制器的关节目标旋转（32 维）"]
        LBL -->|"条件化"| DISC["Motion Discriminator D（风格奖励）"]
        ACT --> PPO["PPO 训练：风格奖励 + 任务奖励"]
        DISC --> PPO
    end
    subgraph S2["阶段二：策略适配（新任务 / 新环境）"]
        FROZEN["冻结：Tprop、可学习 token e、Action Head H、Encoder φ"] --> NEWTOK["复用 / 微调已有任务 Tokenizer，<br/>并新增可训练 Tokenizer Tnew"]
        NEWTOK --> ADP["Action Head 内零初始化 Adapter ξA<br/>+ 每个任务从头训练新的 Discriminator D"]
        ADP --> TASKS["技能组合 / 物体与地形形状变化 / 长程任务"]
        FSM["有限状态机 FSM 查询 one-hot 标签<br/>（长程任务自动切换）"] --> TASKS
    end
    S1 --> S2
```

图依据：论文 §3.3 Foundational Skill Learning、§3.4 Transformer-based Policy Adaptation / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 38/41 |
| 分组 | 05 Hierarchical control |
| 出处 | 2025 · CVPR |
| 论文 | <https://arxiv.org/abs/2503.19901> |
- **代码/项目：** <https://github.com/liangpan99/TokenHSI>

## 核心机制（归纳）

### 1）统一 Transformer 多任务策略

本体感觉 token 与各任务 token（跟随、坐、攀爬、搬运）由 Transformer 编码器自注意力融合，one-hot 任务标签作 attention mask 屏蔽非目标任务 token，MLP Action Head 输出 32 维 PD 目标；用 PPO + 条件化的 motion discriminator（AMP 风格奖励）训练（依据 arXiv:2503.19901 §3.3）。

### 2）适配：冻结主体 + 零初始化 adapter

冻结 Tprop、可学习 token e、Action Head H、Encoder φ，在 Action Head 加零初始化 adapter，新增 / 微调任务 tokenizer，每个新任务从头训练新的 discriminator；长程任务由有限状态机（FSM）切换 one-hot 标签（依据 §3.4）。论文无「上层语言 / VLA 调用底层 WBC / latent skill」的分层结构。

## 结论

**TokenHSI 的立场是用一个 Transformer 多任务策略统一多种人–场景交互技能：任务 token 化 + 掩码，再以零初始化 adapter 和任务 tokenizer 适配新任务，而不是分层调用底层控制器。**

- 起作用的是架构：共享本体感觉 token + 可变长度任务 token，使技能可组合、可适配到新物体 / 地形形状（依据 arXiv:2503.19901 摘要、§3.4）。
- 归位在 awesome-bfm 的 **05 Hierarchical control** 是策展分类；论文策略本身是单一 Transformer 策略，长程任务靠 FSM 切换任务标签。
- 与 [COINS](./paper-coins-compositional-human-scene-interaction.md) 的对照定位：后者做静态语义姿态生成，本文是 **task token 驱动的控制**；代码见 <https://github.com/liangpan99/TokenHSI>。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 常见误区与局限

1. 不要把 TokenHSI 读成「语言 / VLA 上层 + WBC 下层」的分层系统：它是仿真角色上的 Transformer 多任务策略与 adapter 适配（依据 §3.3–§3.4）。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant G as tokenhsi/scripts/gen_data.sh
    participant U as tokenhsi/run.py (parse_task.py)
    participant A as tokenhsi/learning/amp_agent.py
    participant S as Isaac Gym 物理环境
    G->>U: 生成多任务交互参考数据并解析任务注册配置
    U->>A: 将本体感知 token 与任务 token 统一送入 Transformer AMP 策略
    A->>S: 输出通用人形控制动作并采样状态转移轨迹
    S-->>A: 回传判别器风格奖励与任务奖励更新统一策略权重
```
上述时序依据 `liangpan99/TokenHSI` 仓库 `tokenhsi/run.py`、`tokenhsi/utils/parse_task.py`、`tokenhsi/learning/amp_agent.py` 与 `tokenhsi/scripts/gen_data.sh`。

## 与其他工作的对比

| 对比维度 | TokenHSI（本文，arXiv:2503.19901） | [UniHSI #41](./paper-bfm-41-unihsi.md) | [CloSD #39](./paper-bfm-39-closd.md) / [UniPhys #40](./paper-bfm-40-uniphys.md) | [PhysHSI](./paper-amp-survey-15-physhsi.md) |
|---|---|---|---|---|
| **架构组织** | **单一 Transformer 多任务策略**：共享本体 token + 可变长度任务 token（one-hot attention mask），长程靠 FSM 切换 | Prompted chain-of-contacts 组织接触顺序，上层规划调用底层物理技能 | 扩散运动生成与物理仿真闭环校正 / 规划–控制扩散协同 | 单物理人形 AMP 策略 + 物体位姿判别器 + 实机粗–细定位 |
| **新任务/新形态适配** | 冻结主体网络，仅用**零初始化 adapter** 与新任务 tokenizer 适配新物体/地形形状 | 通过改写接触链提示组合交互步骤 | 通过扩散条件重生成轨迹再由底层跟踪 | 面向真机 Unitree G1 搬箱/坐/躺/站起 |
| **训练监督** | PPO + 条件化 motion discriminator（AMP 风格奖励） | 接触链引导全身策略训练 | 扩散生成先验 + 物理仿真校验 | 混合 RSI + 非对称 actor-critic |

## 关联页面

- [PPO（Proximal Policy Optimization）](../methods/ppo.md) — 统一多任务策略用 PPO 更新，并配合任务条件化判别器，需核对任务掩码和奖励。
- [Loco-Manipulation (移动操作)](../tasks/loco-manipulation.md) — 坐、攀爬、搬运等场景交互要求同时满足身体运动、物体与接触约束。

- 技术地图：[bfm-41-papers-technology-map.md](../overview/bfm-41-papers-technology-map.md)
- BFM 概念：[behavior-foundation-model.md](../concepts/behavior-foundation-model.md)
- 人–场景交互合成对照：[COINS](./paper-coins-compositional-human-scene-interaction.md)（静态语义姿态生成 vs TokenHSI 的 task token 控制）
- 原始 source：[bfm_awesome_tokenhsi_arxiv_2503_19901.md](../../sources/papers/bfm_awesome_tokenhsi_arxiv_2503_19901.md)

## 参考来源

- [lucid_arxiv_2608_07746](../../sources/papers/lucid_arxiv_2608_07746.md)
- [bfm_awesome_tokenhsi_arxiv_2503_19901.md](../../sources/papers/bfm_awesome_tokenhsi_arxiv_2503_19901.md) — awesome-bfm 策展摘录
- [bfm_awesome_41_catalog.md](../../sources/papers/bfm_awesome_41_catalog.md) — 41+10 总表
- [wechat_embodied_ai_lab_bfm_41_papers_survey.md](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md) — 微信公众号编译导读
- 论文：<https://arxiv.org/abs/2503.19901>
- 核对（2026-11-02）：对照 arXiv:2503.19901 摘要、§3.3–§3.4，把「核心机制 / 结论 / 常见误区」中的上层语言 / VLA 调用 WBC 分层套话改为论文的 Transformer 多任务策略 + 零初始化 adapter；流程图与论文一致，未改。
- [arXiv PDF](https://arxiv.org/pdf/2503.19901)：已通读方法部分（实验与附录以略读为准）：§1 引言与 §2.2 中的方法概述、§3.2–3.4（物理角色控制、基础技能学习、策略适配）、§4.1 实验设定

## 推荐继续阅读

- [awesome-bfm-papers](https://github.com/friedrichyuan/awesome-bfm-papers) — 完整列表与数据集表
- [A Survey of Behavior Foundation Model](https://arxiv.org/abs/2506.20487) — TPAMI 2025 综述
