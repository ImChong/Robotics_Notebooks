---
type: entity
project_id: modskill
tags: [paper, bfm, behavior-foundation-model, awesome-bfm-papers, hku, upenn]
status: complete
updated: 2027-01-02
arxiv: "2502.14140"
venue: "ICCV 2025"
project: https://yh2371.github.io/modskill/
code: https://github.com/yh2371/ModSkill
summary: "ModSkill 将全身跟踪拆成五个身体部位的技能嵌入与控制器，使用跨部位注意力、失败样本生成和冻结低层的任务迁移。论文评测在 Isaac Gym 完成。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-02-goal-conditioned-learning.md
  - ../methods/diffusion-motion-generation.md
  - ../methods/imitation-learning.md
  - ../methods/whole-body-motion-tracking.md
original:
  - ../../sources/papers/bfm_awesome_modskill_arxiv_2502_14140.md
sources:
  - ../../sources/papers/bfm_awesome_modskill_arxiv_2502_14140.md
  - ../../sources/sites/modskill.md
  - ../../sources/repos/modskill.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
authors:
  - "Yiming Huang"
  - "Zhiyang Dou"
  - "Lingjie Liu"
---

# ModSkill：Physical Character Skill Modularization

> 署名核对（2027-01-02）：[arXiv:2502.14140v1 作者元数据](https://arxiv.org/abs/2502.14140v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

ModSkill 为仿真人形学习五个身体部位的可组合技能编码。各部位控制器共同输出全身跟踪动作，也可冻结后交由任务策略调用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AMASS | Archive of Motion Capture as Surface Shapes | 训练与测试所用人体运动库 |
| AMP | Adversarial Motion Prior | 用判别器约束仿真动作风格 |
| SMPL | Skinned Multi-Person Linear Model | 组织仿真人体的身体模型 |
| PD | Proportional-Derivative | 把网络输出的目标变成关节控制 |
| MPJPE | Mean Per Joint Position Error | 平均关节位置误差 |
| VR | Virtual Reality | 头部与双手三点跟踪协议 |

## 为什么重要

全身跟踪需要关节协同，下游触达或操作又需要定向调用局部技能。ModSkill 将部位控制器的接口显式化，使工程人员可以测试单个部位的技能输入，同时用全身仿真闭环检验其组合过程。该论文位于 [BFM 技术地图](../overview/bfm-41-papers-technology-map.md)的目标条件学习组第 16 项。

## 核心原理

1. 仿真人形的 24 个刚体分为左右腿、左右臂和躯干。各组输入由本体状态与参考动作状态构成。
2. 技能模块化注意力层为部位状态生成查询、键和值。跨部位注意力允许躯干与四肢共享线索，各组输出归一化为 64 维单位范数嵌入。
3. 各部位的低层 MLP 根据对应嵌入输出动作，合并成全身 PD 目标。训练结合动作跟踪、基于全身状态历史的 AMP 风格奖励与能耗约束。
4. 生成自适应采样用失败序列关联的 HumanML3D 文本，通过动作扩散模型补全身样本或局部变体。补充材料的设置每条失败样本生成 3 条新序列。迁移到下游时由高层任务策略输出部位嵌入，低层控制器冻结。

## 流程总览

```mermaid
flowchart TD
    Ref["AMASS 参考运动"] --> Obs["本体状态与参考状态"]
    Obs --> Groups["左右腿、左右臂和躯干"]
    Groups --> Attn["按部位投影，计算跨部位注意力"]
    Attn --> Latent["各部位 64 维技能嵌入"]
    Latent --> Ctrl["五个低层模块"]
    Ctrl --> PD["拼接全身 PD 目标"]
    PD --> Sim["Isaac Gym 仿真"]
    Sim --> Obs
    Sim --> Reward["跟踪、风格与能耗信号"]
    Reward -.-> Ctrl
    Sim --> Fail["失败序列及关联文本"]
    Fail --> Aug["扩散生成全身或目标部位样本"]
    Aug --> Ref
    Goal["下游任务目标与本体观测"] --> Policy["高层任务策略"]
    Policy -->|"技能嵌入"| Ctrl
```

依据 arXiv v1 §3、图 2–4 和附录实现。下游路径使用冻结的低层控制器。

## 实验与评测

作者用 AMASS 清洗后的训练集和测试集做全身与三点 VR 跟踪。补充材料对关节平均偏差超过 0.5 m 的跟踪提前终止。VR 跟踪仅用头和双手三个目标点。

| 论文协议 | ModSkill | 对照 |
|---|---:|---:|
| AMASS-Test 全身跟踪，成功率 / 全局 MPJPE | 99.3% / 32.2 mm | PHC+ 99.2% / 36.1 mm |
| AMASS-Test 三点 VR 跟踪，成功率 / 全局 MPJPE | 93.4% / 83.2 mm | PULSE 93.4% / 88.6 mm |
| 转向 / 触达 / 击打，归一化回报 | 0.93 / 0.79 / 0.88 | PULSE 0.92 / 0.77 / 0.88 |

## 与完整控制器及冻结技能方案对比

表 3 中仅按部位建低层控制器时，全局 MPJPE 为 35.9 mm。加入注意力为 32.4 mm，再加生成采样为 32.2 mm，后两项的成功率同为 99.3%。读消融时应同时看误差和成功率。论文还指出，转向、击打等依赖全身动作模板的任务，模块组合的搜索在训练初期较慢。

## 结论

仿真结果支持用部位模块改善跟踪并复用技能接口，下游收益取决于任务如何组合各部位。

- 选模型时同时比较成功率、全局误差和逐关节误差。固定阈值会掩盖末端关节的细节偏差。
- 先用相同数据划分评估部位模块与注意力，再判断失败样本增广的边际收益。
- 对触达和全身击打分别测试高层策略的收敛与部署误差。
- 先复验仿真协议和动作接口。若部署到机器人，再独立验证执行器、接触、时延和安全限制。

## 工程实践

- 论文使用 Isaac Gym、单张 A6000 和 3,072 个并行环境，训练约 20 亿步，控制 30 Hz、仿真 60 Hz。
- 作者项目页已给出可下载的训练和评测实现，以及外部数据和预训练权重的下载入口。按 README 准备 AMASS 动作文件和相关依赖。
- 固定提交的 README 入口仍导入 `phc.*`，Hydra 配置路径指向 `../phc/data/cfg`，而检出的源码和配置在 `modskill/` 下。复现前应核对该路径及 Isaac Gym 依赖。代码和入口已静态核对，未运行 GPU 训练或评测。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as modskill/run_hydra.py
    participant Runner as rl_games Runner
    participant Env as create_rlgpu_env / HumanoidIm
    participant Train as IMAmpAgent
    participant Player as IMAMPPlayerContinuous
    participant Net as AMPModSkillNetworkBuilder / ModSkillNetwork
    participant Gen as GenerativeAdaptiveSampling

    CLI->>Runner: 注册 im_amp 与 amp_pnn，加载和运行配置
    Runner->>Env: 经 parse_task 创建 rlgpu 环境，加载参考动作
    alt 训练
        Runner->>Train: 启动 im_amp 训练
        Train->>Net: 批量观测进入动作网络
        Net-->>Train: 部位动作拼接后的全身动作分布
        Train->>Env: 步进仿真并收集回报
        opt auto_pmcp_generative
            Train->>Gen: update_training_data 传入失败动作键
            Gen-->>Train: 追加合成参考动作
        end
    else test=True 且 im_eval=True
        Runner->>Player: 载入 checkpoint 并执行评测
        Player->>Net: 根据观测取动作
        Player->>Env: 执行动作并收集逐步统计
        Env-->>Player: 参考跟踪与终止信息
    end
```

时序对应[官方源码固定版本](../../sources/repos/modskill.md)中的入口、`learning/im_amp.py`、`learning/im_amp_players.py` 及 `env/tasks/humanoid_im.py`。生成分支受环境配置开关控制。

## 局限与风险

主要证据来自 AMASS 和仿真人物。附录指出部分手、脚末端仍存在较高局部误差。动作插值与组合的示范不能替代对新物体、身体构型和真机接触的验证。

## 关联页面

- [行为基础模型](../concepts/behavior-foundation-model.md) — 预训练和任务适配的路线概览。
- [目标条件学习：BFM 技术地图](../overview/bfm-category-02-goal-conditioned-learning.md) — 与 PHC、ASE、PULSE 的同组索引。
- [扩散运动生成](../methods/diffusion-motion-generation.md) — 参考序列生成与局部动作约束。
- [模仿学习](../methods/imitation-learning.md) — 不同示范数据与策略训练方式。
- [全身运动跟踪](../methods/whole-body-motion-tracking.md) — 连到机器人低层控制的建模与评测。
- [BFM 纵深路线 Stage 2](../../roadmap/depth-bfm.md#stage-2-跟踪主线从-deepmimic-到-hover) — 在跟踪主线中对照 PHC 与部位技能控制。

## 参考来源

- [arXiv v1 论文核读](../../sources/papers/bfm_awesome_modskill_arxiv_2502_14140.md) — 2026-12-30 复核正文、表格、图与补充材料。
- [官方项目页归档](../../sources/sites/modskill.md) · [官方仓库归档](../../sources/repos/modskill.md)
- [BFM 论文策展索引](../../sources/papers/bfm_awesome_41_catalog.md) · [公众号编译导读](../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md)

## 推荐继续阅读

- [arXiv:2502.14140v1 PDF](https://arxiv.org/pdf/2502.14140v1)
- [作者项目页](https://yh2371.github.io/modskill/)
- [固定版训练与评测入口](https://github.com/yh2371/ModSkill/tree/7a0b964a3735ee71bb845592de670c687e0c4568)
