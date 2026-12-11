---
type: entity
tags: [paper, world-models, survey-curated, embodied-wm-six-routes]
status: complete
updated: 2026-12-10
arxiv: "2608.09730"
venue: "curated"
summary: "World Tokens（具身世界模型六路线专题）：训练期世界监督、推理期裁剪生成分支的 WAM 趋势代表。"
original: ../../sources/papers/world_tokens_arxiv_2608_09730.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md
  - ../../sources/papers/world_tokens_arxiv_2608_09730.md
related:
  - ../overview/embodied-wm-six-routes-technology-map.md
  - ../overview/embodied-wm-route-action.md
  - ../methods/generative-world-models.md
  - ../concepts/world-action-models.md
---

# World Tokens

**World Tokens** 收录于 [具身智能研究室 · 具身世界模型六路线综述](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) **行动主导型** 段。本页为知识库 **策展编译** 详情节点；量化指标以原文 PDF / 项目页为准。

## 一句话定义

训练期世界监督、推理期裁剪生成分支的 WAM 趋势代表。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 根据状态与动作预测未来观测/状态 |
| WAM | World Action Model | 联合未来与动作生成的具身策略 |
| MPC | Model Predictive Control | 滚动时域优化选动作 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |

## 为什么重要

- 属于六路线 taxonomy 的 **行动主导型**：综述按「行动主导型」归类；但论文自身是 **训练期** 用未来视频去噪的梯度塑造 world tokens，**部署时整条视频分支被移除**，只剩 VLM + World Adapter + 动作专家，无在线视频模型推理（依据 arXiv:2608.09730v1 摘要、§1、§3.5）。
- 与 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md) 中同段工作对照阅读，避免与 WAM/评估/记忆类节点混淆。

## 流程总览

```mermaid
flowchart TD
    A["多视角 RGB 观测 ot + 语言指令 ℓ"] --> B["预训练 VLM(Qwen3-VL-2B)<br/>编码为变长 patch / 语言 token ht"]
    B --> C["World Adapter：Perceiver 式重采样<br/>K 个可学习 query 经 L 个块交叉注意"]
    C --> D["K=256 个 world tokens qt"]
    D --> E["动作专家：DiT flow-matching<br/>以 qt 为唯一视觉语言上下文"]
    E --> F["H 步动作块<br/>(部署用 4 步 flow 积分)"]
    D -.->|"仅训练"| G["投影 pρ → q_wm"]
    H["未来 RGB 片段 vt<br/>冻结 VAE 编码为 zt"] -.->|"仅训练"| I["预训练视频去噪器 Wω(Cosmos Predict2.5-2B)<br/>以 q_wm 为交叉注意上下文"]
    J["主视角 Canny 边缘图<br/>VAE 编码作首帧结构锚点"] -.->|"仅训练"| I
    G -.-> I
    I -.->|"视频去噪损失 Lvid 的梯度回传到 qt"| D
    E --> K["总损失 L = Lact + 0.5·Lvid"]
    I -.-> K
```

图依据：论文 §3.2 至 §3.5 / Fig.2（虚线为仅训练分支，部署时移除）

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

### 源码运行时序图

**不适用**：已核对 arXiv:2608.09730 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 核心信息

| 项 | 内容 |
|----|------|
| **路线** | 行动主导型 |
| **arXiv** | [2608.09730](https://arxiv.org/abs/2608.09730) |
| **文内角色** | 训练期世界监督、推理期裁剪生成分支的 WAM 趋势代表。 |

## 结论

**World Tokens 在六路线框架下的读法：先看预测输出被谁消费，再看是否改善真实行动——而非只看网络新旧或画面观感。**

- 归入 **行动主导型** 的判断标准是 **闭环职责**，不是模型架构标签。
- 与同路线邻接工作对照时，优先比较 **动作条件性、物理一致性与部署接口**。
- 细节数字与开源状态以原文为准；本页服务图谱导航与交叉引用。

## 实验与评测

- **本页无量化数字**：六路线综述只给出该工作在 taxonomy 中的定位，未转述实验表格；成功率、消融与实机协议以 [综述原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ) 指向的论文 / 项目页为准。
- **该路线该看的指标**：真机执行成功率、动作条件性（预测是否随动作改变）与推理时延。
- **综述的评价取向**：按文内判断「评价从画质转向行动效用」，读实验时先问预测是否改善了真实执行，再看画面观感（见 [六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)）。

## 与其他工作对比

- **同路线邻接工作**（综述 **行动主导型** 段）：[Riemann-1.0](./paper-riemann-1.md)、[MotionWAM](./paper-motionwam-humanoid-loco-manipulation-wam.md)、[FLEX-π](./paper-flex-pi.md)。
- **对照要点**：World Tokens 把世界建模当 **训练期监督**，推理期裁剪生成分支换时延；保留生成的 WAM 则用推理成本换「可检视的未来」——这是同一路线内的部署取舍，不是优劣。
- **跨路线区分**：行动主导型的闭环职责在综述里被表述为「执行时未来建模与动作生成显式耦合」（World Tokens 本身并非如此：部署时无未来建模分支）；与其他路线的分界是 **预测结果被谁消费**，不是模型架构或参数量。定量对照回到各自原文，本页不做跨论文数字拼接。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [具身世界模型六路线技术地图](../overview/embodied-wm-six-routes-technology-map.md)
- [行动主导型 分类 hub](../overview/embodied-wm-route-action.md)
- [Generative World Models](../methods/generative-world-models.md)
- [World Action Models](../concepts/world-action-models.md)

- [动作分块](../methods/action-chunking.md)：对照动作预测与执行接口。

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part1.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part1.md)
- [world_tokens_arxiv_2608_09730.md](../../sources/papers/world_tokens_arxiv_2608_09730.md)
- [wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md](../../sources/blogs/wechat_embodied_ai_lab_wm_six_routes_survey_2026-08-25.md)
- [arXiv PDF](https://arxiv.org/pdf/2608.09730)：已通读方法部分（实验与附录以略读为准）：摘要、§3 Method（3.1 至 3.5）、§4.1 实验设置
- 核对（2026-11-02）：对照 arXiv:2608.09730v1（唯一版本）摘要、§1、§3.5：部署时视频分支（tokenizer、去噪器、结构锚点、未来目标）全部移除，已改正「为什么重要」中「部署时动作生成与未来建模显式耦合」的说法，并给跨路线区分处加注。

## 推荐继续阅读

- [具身世界模型六路线原文](https://mp.weixin.qq.com/s/mmIJRp9g6NqblMCjd9D5GQ)
