---
type: entity
tags:
- paper
- world-models
- shenlan-survey
- open-source
- google-deepmind
- nyu
- stanford
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2026-12-11
arxiv: '2506.00613'
venue: —
summary: WM 作策略评估虚拟靶场；VLM 奖励 + MC 模拟，与真机排名高度相关。
related:
- ../overview/world-models-15-open-source-technology-map.md
- ../overview/world-models-route-03-virtual-sandbox.md
- ../overview/robot-world-models-training-loop-taxonomy.md
- ../methods/generative-world-models.md
- ../concepts/world-action-models.md
- ./paper-driftworld.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/vla.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
sources:
- ../../sources/repos/worldgym-web-client.md
- ../../sources/papers/shenlan_wm_survey_15_worldgym.md
- ../../sources/papers/shenlan_world_models_15_reference_catalog.md
- ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
- ../../sources/papers/rcl_awesome_wam_ref_75da67884f9b1e1a961e_worldgym-world-model-as-an-environment-f.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
project_id: shenlan-wm-15-worldgym
original:
  - ../../sources/papers/shenlan_wm_survey_15_worldgym.md
---

# WorldGym

**WorldGym** 收录于 [深蓝具身智能 · 世界模型 15 开源项目专题](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg) **第 15/15** 篇，归类为 **03 虚拟沙盒**。

## 一句话定义

WM 作策略评估虚拟靶场；VLM 奖励 + MC 模拟，与真机排名高度相关。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |

## 为什么重要

- WM 作策略评估虚拟靶场；VLM 奖励 + MC 模拟，与真机排名高度相关。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 03**。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 15/15 |
| 路线 | 03 虚拟沙盒 |
| 出处 | — |
| 文内引用 | 13（2026-06-02，策展） |
| arXiv | [2506.00613](https://arxiv.org/abs/2506.00613) |

## 核心机制（归纳）

### 1）策展导读要点

世界模型作为 RL/评估虚拟环境，在想象中 rollout 替代昂贵真机试错；强调物理一致性与下游策略增益。

### 2）策展导读要点

WM 作策略评估虚拟靶场；VLM 奖励 + MC 模拟，与真机排名高度相关。

### 方法流程图

```mermaid
flowchart LR
    A["世界模型虚拟靶场"] --> B["策略想象中 rollout 与 MC 模拟"]
    B --> C["VLM 奖励打分"]
    C --> D["策略评估排名 (对齐真机表现)"]
```

## 结论

**WorldGym 把世界模型的用途定位在「评估」而不是「控制」：用 VLM 奖励 + MC 模拟在想象中给策略打分，价值取决于排名与真机是否一致。**

- 真正的成立条件是 **与真机排名高度相关**，而不是生成画面的观感——只要排序对，就能替代一部分昂贵真机试错。
- 属于 [世界模型 15 项目地图](../overview/world-models-15-open-source-technology-map.md) **路线 03 虚拟沙盒**：强调物理一致性与下游策略增益，而非渲染质量。
- 与 [DriftWorld](./paper-driftworld.md) 可对照：后者走 1-step drifting 快评估 / 推理时搜索的路径。
- 本页为清单索引条目（引用 13，2026-06-02 策展）；量化 benchmark、消融与实机指标以原文 PDF / 项目页为准。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as 交互页面
  participant B as 浏览器 WebSocket
  participant C as 演示后端
  participant D as 画面容器
  A->>B: 连接并监听服务消息
  B->>C: 发送对应的交互按键
  C->>B: 返回画面与会话状态
  B->>A: 分派消息
  A->>D: 更新画面和排队状态
```

以官方提供的网页交互客户端为例。论文给出的评测与服务端模型内部不在这一路径内。

> 核对依据（2026-12-07）：[`world-model-eval/world-model-eval.github.io@dd9132a7`](https://github.com/world-model-eval/world-model-eval.github.io/tree/dd9132a75a73290825cae71a8c236caaabf7dabd) 的 [`index.html`](https://github.com/world-model-eval/world-model-eval.github.io/blob/dd9132a75a73290825cae71a8c236caaabf7dabd/index.html)。

## 常见误区

1. 开源 WM 项目的引用量与 **控制一致性/下游任务增益** 无简单线性关系；复现前需核对 License 与权重。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他页面的关系

- 路线 hub：[world-models-route-03-virtual-sandbox.md](../overview/world-models-route-03-virtual-sandbox.md)
- 总地图：[world-models-15-open-source-technology-map.md](../overview/world-models-15-open-source-technology-map.md)
- 外延对照：[DriftWorld](./paper-driftworld.md) — 1-step drifting 快评估 / 推理时搜索
- 原始 source：[shenlan_wm_survey_15_worldgym.md](../../sources/papers/shenlan_wm_survey_15_worldgym.md)

## 工程实践

网页演示便于检查交互输入与生成画面的关系。复核论文里的策略排名时，另对照实验任务、动作接口及评价模型。

## 局限

网页只公开客户端路径。评测与物理一致性的结论以论文场景和误差统计为边界。

## 原文复核

- §2–3：动作条件自回归视频模型作为环境，被测策略读生成帧并回送动作，VLM 读取轨迹和语言指令给成功判定；附录 A/B 分别给视频模型及 VLM 提示与误差分析。
- §4 图 4a：对论文测试范围内的真机任务与模型评估，Pearson r=0.78；不是两者成功率相同，也不支持给任意策略排序。附录 C–E 分列视频预测／扩散策略及 Bridge、Google Robot、OOD 初始图和干扰物实验。

详见[作者原文归档](../../sources/papers/shenlan_wm_survey_15_worldgym.md)。

## 参考来源

- [WorldGym 官方交互演示](../../sources/repos/worldgym-web-client.md)

- [shenlan_wm_survey_15_worldgym.md](../../sources/papers/shenlan_wm_survey_15_worldgym.md)
- [shenlan_world_models_15_reference_catalog.md](../../sources/papers/shenlan_world_models_15_reference_catalog.md)
- [wechat_shenlan_world_models_15_open_source_2026.md](../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md)

- [`sources/papers/rcl_awesome_wam_ref_75da67884f9b1e1a961e_worldgym-world-model-as-an-environment-f.md`](../../sources/papers/rcl_awesome_wam_ref_75da67884f9b1e1a961e_worldgym-world-model-as-an-environment-f.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://proceedings.iclr.cc/paper_files/paper/2026/hash/7f5e909ac0324db03506b380c695ffaf-Abstract-Conference.html>

## 推荐继续阅读

- [arXiv:2506.00613](https://arxiv.org/abs/2506.00613) — 论文全文
- [深蓝具身智能原文](https://mp.weixin.qq.com/s/KZT8sI4n7GvHWyM20wN3gg)

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7f5e909ac0324db03506b380c695ffaf-Abstract-Conference.html)

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [robot-world-models-training-loop-taxonomy](../overview/robot-world-models-training-loop-taxonomy.md)
- [world-action-models](../concepts/world-action-models.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [vla](../methods/vla.md)
- [locomotion](../tasks/locomotion.md)
