---
type: entity
project_id: aglr
title_en: "AGLR: Attribute-Guided Latent Refinement for Fine-Grained Humanoid Motion Generation and Editing"
status: complete
updated: 2026-12-10
arxiv: "2611.34519"
project: https://syuan8889.github.io/AGLR-project/
tags: [paper, humanoid, motion-generation, motion-editing, ucas, ict, noetix]
summary: "用 21 维时变几何属性指定要改的动作，在源潜变量上单次预测残差，同时约束非目标属性和关节；生成的参考由独立跟踪策略执行。"
original: ../../sources/papers/aglr_arxiv_2611_34519.md
sources:
  - ../../sources/papers/aglr_arxiv_2611_34519.md
  - ../../sources/sites/aglr.md
related:
  - ../methods/diffusion-motion-generation.md
  - ../concepts/whole-body-tracking-pipeline.md
  - mimiclite.md
  - bones-seed.md
---

# AGLR：面向细粒度人形动作生成与编辑的属性引导潜空间细化

**AGLR: Attribute-Guided Latent Refinement for Fine-Grained Humanoid Motion Generation and Editing** · Shuai Yuan 等 · [arXiv:2611.34519v1](https://arxiv.org/abs/2611.34519v1)

## 一句话定义

AGLR 用可随时间变化的数字控制量修改既有或新生成的人形参考动作，例如走路时只抬右臂，调整幅度的同时尽量保留原来的步态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WGAR | Whole-body Geometric Attribute Representation | 每帧 21 维几何编辑接口 |
| ARA | Attribute Residual Adapter | 对源潜变量预测一次加法修正 |
| VAE | Variational Autoencoder | 编码和解码机器人动作序列 |
| ASR | Attribute Success Rate | 选中属性全部满足容差的帧占比 |
| NAD / NJD | Non-target Attribute Drift / Non-target Joint Drift | 非目标属性漂移 / 关节角偏差 |

## 核心信息

| 项 | 内容 |
| --- | --- |
| 机构 | 中国科学院大学、中国科学院计算技术研究所、松延动力（Noetix Robotics） |
| 数据 | 采用特权跟踪器得到的 HumanML3D-G1 机器人空间序列，保留 19,728 训练样本、3,766 测试样本 |
| 动作表示 | 50 Hz 的 RPR39：29 个关节角，加上根部平移增量、高度、偏航增量和局部 6D 旋转 |
| 输出 | RPR39 参考动作，不直接输出电机命令；真机由 MimicLite 跟踪 |

## 为什么重要

语言适合描述要做什么，却难精确表达改多少、何时开始。直接给所有关节目标又不必要。AGLR 把[动作生成](../methods/diffusion-motion-generation.md)和局部编辑拆开，并用[全身动作跟踪](../concepts/whole-body-tracking-pipeline.md)把参考交给执行端。

## 主要技术路线（核心机制）

1. **属性定义。** 正运动学从机器人轨迹提取两臂、两腿各自的前伸、外展、抬高（12 维）、躯干姿态（3 维）及根部轨迹和朝向（6 维）。臂用躯干参考系、腿用骨盆系、根用初始航向系；四肢归一化延伸量不等于米，位置和角度分别用米和弧度。
2. **有源细化。** 文本生成由蒸馏出的四步 latent flow 提供基底；编辑已有动作则用 VAE 编码。逐帧目标和掩码交给 ARA，在基底潜变量上加一次残差再解码。重复编辑可复用原基底，既不重新 flow 采样也不做测试时优化。
3. **同时保留属性与关节。** 配对目标、恒等和选择性编辑三支监督训练 ARA。没有成对编辑目标时，以目标属性误差加非目标属性与坐标保留约束监督，并加入关节限位惩罚。未选中的属性约束不等于逐关节硬锁。

### 流程总览

```mermaid
flowchart LR
    TEXT["文本"] --> FLOW["四步 latent flow"]
    SRC["已有机器人运动"] --> ENCODE["VAE 编码"]
    FLOW --> BASE["可缓存的源潜变量"]
    ENCODE --> BASE
    BASE --> ARA["ARA 单次预测并叠加残差"]
    TARGET["逐帧 WGAR 目标与掩码"] --> ARA
    ARA --> DECODE["VAE 解码成 RPR39 参考"]
    DECODE --> TRACK["独立 MimicLite 跟踪器"]
    TRACK --> G1["Unitree G1"]
```

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

- **别混三种延迟。** 作者报告 RTX 4090D、batch 1 下，对已缓存的 500 帧潜变量，细化加 GPU 解码 9.1 ms（90 次计时）；计入源处理和输出转换为 13.15 ms。受控文本生成的端到端测量为 90.09 ms。均不是电机周期，也不证明可流式编辑。
- **接跟踪器前验收。** 从单通道、平滑时变目标开始，分别检查非目标关节误差、接触和跟踪稳定性，不用低属性误差替代姿态可执行性。
- **源码运行时序图：不适用。** [项目页](https://syuan8889.github.io/AGLR-project/)仅有代码占位及 Studio、真机预录演示，未找到官方实现和权重。

## 实验与评测

| 设置 | 作者报告 | 读法 |
| --- | --- | --- |
| HumanML3D-G1 受控生成（表 2） | ASR 80.34%，ProjFlow 73.66% | 同一请求中所有选中属性需同帧满足容差；不是机器人任务成功率 |
| HumanML3D-G1 源动作编辑（表 3） | 属性保留门限下 76.81%，关节保留门限下 77.28% | NAD ≤ 0.30 与 NJD ≤ 3° 分开计分；不表示两项同时通过 |
| 无双保留项（表 4） | 生成 ASR 提至 85.55%，编辑两项跌至 7.79% / 6.01% | 只优化目标会把非目标动作也改掉 |
| BONES-SEED-G1（表 5–6） | 2,000 条零样本生成 ASR 75.61%；源编辑 74.28% / 74.35% | 不在该数据上微调；仍是同 G1 形态的跨数据集测试 |
| G1 真机（§4.7、附录 A） | 展示单侧肢体、组合、时变和转向修改 | 独立 PPO 跟踪，定性样例，不是部署成功率 |

## 结论

**一次残差预测可以快，但是否保住原动作，要看目标与非目标指标一起怎么变。**

1. 同时报目标满足率和非目标漂移，不只看生成 ASR。
2. 重复编辑时复用原始潜变量；冷启动与缓存计时分开。
3. 工程接入区分运动参考、机器人跟踪和真机安全，不把视频当稳定性证明。
4. 超过 500 帧或有实时流式需求时，先验证跨窗连续性，再考虑接入。

## 与其他工作对比

- 和 MotionLCM 相比，AGLR 的受控生成在论文比较中目标满足率更高，但 90.09 ms 稍慢于 85.95 ms，不是所有设置最快。
- TRACE 的受保护关节可精确保留，表中 NJD 为零；AGLR 的保留是软约束，但在该测试的保留约束成功率上更高。
- [MimicLite](mimiclite.md) 是下游跟踪器，不能拿其闭环控制职责替代 AGLR 的源动作编辑职责。

## 局限与风险

- 上限 500 帧、50 Hz（约 10 秒），模型同时处理整条序列。未验证分钟级或直接流式编辑。
- 只核对了作者报告的 G1 和两个动作测试集，不能外推到其他硬件或证明复杂接触稳定。
- 预训练与编辑权重尚无可用发布入口，无法独立复现作者延迟及指标。

## 关联页面

- [扩散式动作生成](../methods/diffusion-motion-generation.md)
- [全身动作跟踪管线](../concepts/whole-body-tracking-pipeline.md)
- [BONES-SEED](bones-seed.md)
- [动作生成纵深 Stage 3](../../roadmap/depth-motion-generation.md)

## 参考来源

- [论文全文与附录核对](../../sources/papers/aglr_arxiv_2611_34519.md)
- [官方项目页与开放核查](../../sources/sites/aglr.md)

## 推荐继续阅读

- [作者 G1 基础动作与编辑后的对照演示](https://syuan8889.github.io/AGLR-project/#real-world)
