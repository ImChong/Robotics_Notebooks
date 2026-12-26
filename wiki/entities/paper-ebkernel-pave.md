---
type: entity
project_id: ebkernel-pave
arxiv: "2608.30378"
tags: [paper, wam, jepa, vla, ebkernel, ecnu, shanghai-ai-lab]
status: complete
updated: 2026-12-25
summary: "PAVE（Cog-WM Manip 1.0）以局部/按剩余轨迹比例的未来隐表征监督 actor，并用动作后果辅助离线 value critic，保留有效失败轨迹的预测价值、通过质量条件选择行为；同数据对照在 LIBERO-Plus 和 RoboTwin Random 分别 +5.0/+4.5 个百分点。"
original:
  - ../../sources/papers/ebkernel_pave_arxiv_2608_30378.md
sources:
  - ../../sources/papers/ebkernel_pave_arxiv_2608_30378.md
  - ../../sources/sites/ebkernel-cog-wm-1-0.md
related:
  - ../methods/vla.md
  - ../methods/value-based-reinforcement-learning.md
  - ../concepts/world-action-models.md
  - ./ebkernel-cog-wm.md
---

# PAVE（EBKernel）：预测与偏好分离的世界动作策略

## 一句话定义

具脑磐石的 Cog-WM Manip 1.0 对应 PAVE，将物理上有效的失败片段用于学习未来、并给动作相对质量分配正负条件，使同一个 actor 可以从失败中学习而不必无条件重现失败行为。本页是 arXiv:2608.30378 的 PAVE，与同名多机器人项目不同。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| PAVE | Predictive Alignment and Value-Guided Evolution | 多尺度预测与价值引导策略进化 |
| JEPA | Joint-Embedding Predictive Architecture | 预测嵌入而不是生成像素 |
| ACP | Advantage Conditioning for Policies | 将片段相对优势变为行为条件 |
| OOF | Out-of-Fold | 按 episode 排除被评分记录的 critic |
| DiT | Diffusion Transformer | 流匹配动作解码器 |

## 为什么重要

失败是数据还是坏示范是两个问题。掉落物品的运动仍是真实动力学证据，但掉落前后的动作值得重复与否要由价值监督另行判断。PAVE 在训练而非在线搜索环节分离这两种监督。

| 条目 | 内容 |
| --- | --- |
| 机构 | 华东师范大学（ECNU）、具脑磐石（EBKernel Technologies）、上海人工智能实验室（Shanghai AI Lab） |
| 论文 | [arXiv v3](https://arxiv.org/abs/2608.30378v3)，2026-09-18；PDF 首页 PAVE: Separates Prediction from Preference in World-Action Policies；arXiv v1/v3 落地页题名仍为 Predictive Alignment and Value-Guided Evolution for World-Action Policies |
| 证据 | LIBERO 系列、RoboTwin 20任务、S1 两任务真机 |
| 开源 | 论文及官方报告已公开；未找到本策略可获取的实现和权重 |

## 核心原理

```mermaid
flowchart LR
 A["示范和有效部署片段（成功 / 失败）"] --> B["局部 + 轨迹相对锚点"]
 B --> C["冻结 JEPA 双帧目标"]
 C --> D["辅助余弦监督 Qwen LoRA"]
 A --> E["按 episode 划分 critic 训练"]
 E --> F["回报分布 + 动作后果预测"]
 F --> G["折外片段评分与正负条件"]
 G --> H["流匹配动作学习"]
 D --> I["共享 actor 表征"]
 H --> I
 J["当前观测 + 任务 + 本体 + positive"] --> K["部署 actor（四次 Euler）"]
 I --> K
 K --> L["20 步动作块"]
```

Actor 输入 V-JEPA 2.1 ViT-L/16 冻结特征，384² 每视图576×1024，投影至宽896的 Qwen2.5-0.5B（LoRA r32），64动作占位与本体信息进入16层 DiT，另有32个仅受动作损失梯度的 learnable queries。默认动作长度 H=N=20，LIBERO双视图7维；RoboTwin/S1三视图14维。

训练中局部偏移31，长程锚点为剩余轨迹 0.25/0.5/0.75/1 的位置；冻结 teacher 编当前和真实未来的两帧。预测只监督视觉位置隐藏态：因果注意力下看不到后面的任务/质量 token，不能用来反事实模拟任意动作。过近重复目标去重加权，跨 episode、人工接管、未知终局的非法片段掩蔽。

独立 critic 以 pooled V-JEPA 2.1 + Gemma-2-2B 融合为512维，201个[-1,0]回报分布 bins 的期望为 V(s)，另一头拼接执行动作 H×d 预测未来 latent；动作只进入预测头，value 头估计状态价值而非 Q(s,a)。同一折外 critic 给起点和终点打分；片段分数是累计归一化奖励+非终止时终点价值−起点价值。任务内前30%正条件，其余负条件；演示为正；30%条件 dropout，使同一 actor 学到无条件分布。三轮每轮96个新仿真 episode／组／seed；每轮 actor 30k更新，两个 critic 各8k。部署固定 positive。

## 仿真与真机评测中的同数据对比

| 测量（v3 作者报告） | 最近同数据控制 | PAVE |
| --- | ---: | ---: |
| LIBERO | 97.5 ± 0.3% | 98.9 ± 0.2% |
| LIBERO-Plus | 82.0 ± 0.7% | 87.0 ± 0.7% |
| RoboTwin Clean / Random（20任务） | 82.5 / 40.7% | 86.8 / 45.2% |
| S1 桌面整理 | 80.0 ± 1.0% | 85.7 ± 3.5% |
| S1 烧杯倾倒 | 84.7 ± 1.5% | 92.0 ± 2.0% |

仿真为5训练 seed；LIBERO-Plus 测试扰动数据与训练/选参隔离，RoboTwin Random 是指定20任务联合随机化。真机每项120示范，三轮每轮新增50次物理 rollout，共两个任务300次新经验；每方法每任务3训练 seed×100评估，表中不确定性是 seed 样本 SD、非置信区间。物理实验真实执行但不支持全部家务或安全认证。

消融：固定数据/目标对数量，四相对锚点 87.0/45.2，固定偏移83.6/42.2；仅成功轨迹用于预测 83.5/41.8；critic 去 JEPA 损失85.5/44.3。两折等总优化步骤84.1/42.7，不能把性能增益都归因于交叉拟合。

## 工程实践

H200 两LIBERO视图 batch1 同配置，1.29B、10.60GB、p50 63.60ms/p95 71.00ms 每20步块；完整预测头和 critic 离线，四次 Euler 不是单步推理。每轮 actor 31.2、critic 8.4 GPU-h，不含采集/处理。

## 源码运行时序图

**不适用**：截至核验日，论文及 [Cog-WM 1.0 官方报告](https://www.ebkernel.com/research/cog-wm-1.0/) 未提供可公开获取的本项目训练/部署源码。上图是按论文描述整理的模块边界，不是实测调用栈。

## 局限与风险

相对动作标签不是保证正优势、安全或者未见动作反事实价值；episode 交叉拟合防直接自拟合而非消除策略分布偏差；质量条件会受标签污染，在线无 critic 安全过滤。冻结 target 与在线 actor 无未来信息连接不等于所有训练评估都无混淆。官方旧报告 Manip 98.2/84.6/43.2%（三个随机种子）与 v3 表不同，不能合并为同一次试验；原始权重、轨迹和代码未取得。

## 结论

PAVE 最可借鉴处是按监督角色选择同一经验：

- 明确有效预测 pair 与行为优劣是独立问题。
- 先对齐动作块长度与优势评价窗口，分 episode 排除打分数据。
- 用 matched-pool 比较而非将额外采集效果误当机制收益。
- 推理计时、离线训练和真机安全评估分开报告。

## 关联页面

- [VLA](../methods/vla.md)
- [价值型强化学习](../methods/value-based-reinforcement-learning.md)
- [世界动作模型](../concepts/world-action-models.md)
- [Cog-WM 路线](ebkernel-cog-wm.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [PAVE v3](https://arxiv.org/pdf/2608.30378v3)
- [Cog-WM 1.0 技术报告](https://www.ebkernel.com/research/cog-wm-1.0/)

## 参考来源

- [PAVE 论文原文归档](../../sources/papers/ebkernel_pave_arxiv_2608_30378.md)
- [官方技术报告](../../sources/sites/ebkernel-cog-wm-1-0.md)
