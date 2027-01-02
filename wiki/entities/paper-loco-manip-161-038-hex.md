---
type: entity
tags: [paper, loco-manipulation, loco-manip-161-survey, humanoid]
status: complete
updated: 2027-01-02
venue: curated
summary: "HEX 将视觉语言目标和历史观测对齐到跨本体表征，结合形态感知统一本体预测与流匹配动作专家，预测人形机器人的全身动作。"
related:
  - ../overview/humanoid-loco-manip-161-papers-technology-map.md
  - ../overview/loco-manip-161-category-02-upper-body-interface.md
  - ../tasks/loco-manipulation.md
  - ./x-humanoid.md
sources:
  - ../../sources/papers/loco_manip_161_survey_038_hex.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md
  - ../../sources/papers/humanoid_loco_manip_161_catalog.md
  - ../../sources/repos/open-x-humanoid.md
  - ../../sources/repos/hex.md
  - ../../sources/papers/loco-manip-161-038-hex_arxiv_2604_07993.md
  - ../../sources/sites/loco-manip-161-038-hex-project.md
arxiv: "2604.07993"
project_id: hex-humanoid-aligned-experts
original:
  - ../../sources/papers/loco-manip-161-038-hex_arxiv_2604_07993.md
authors:
  - "Shuanghao Bai"
  - "Meng Li"
  - "Xinyuan Lv"
  - "Jiawei Wang"
  - "Xinhua Wang"
  - "Fei Liao"
  - "Chengkai Hou"
  - "Langzhe Gu"
  - "Bowei Zhang"
  - "Wanqi Zhou"
  - "Kun Wu"
  - "Ziluo Ding"
  - "Zhiyuan Xu"
  - "Lei Sun"
  - "Shanghang Zhang"
  - "Zhengping Che"
  - "Jian Tang"
  - "Badong Chen"
---

# HEX

**HEX** 收录于 [具身智能研究室 · 人形 Loco-Manip 161 篇长文](https://mp.weixin.qq.com/s/pACh9EhsISiyPGdiiR0C3A) **第 038/161** 篇，归类为 **02 上半身中心控制与移动操作接口**。

> 署名核对（2027-01-02）：[arXiv:2604.07993v3 作者元数据](https://arxiv.org/abs/2604.07993v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

HEX 将视觉语言目标和历史观测对齐到跨本体表征，结合形态感知统一本体预测与流匹配动作专家，预测人形机器人的全身动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制层 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态策略 |

## 为什么重要

- HEX 将视觉语言目标和历史观测对齐到跨本体表征，结合形态感知统一本体预测与流匹配动作专家，预测人形机器人的全身动作。
- 人形 Loco-Manip 161 篇 **#038/161** · 上半身中心控制与移动操作接口。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 038/161 |
| 分组 | 02 上半身中心控制与移动操作接口 |
| 原文题目 | HEX: Humanoid-Aligned Experts for Cross-Embodiment Whole-Body Manipulation |
| 机构 | Beijing Innovation Center of Humanoid Robotics、Xi’an Jiaotong University、Nankai University、Peking University |
| 发表日期 | 2026年5月19日 |
| 论文与项目 | [arXiv:2604.07993v3](https://arxiv.org/abs/2604.07993v3)、[项目页](https://hex-humanoid.github.io/) |

## 核心机制（归纳）

### 跨本体计算链

历史查询特征缓存保留前序视觉观测。形态感知 MoE 对齐不同本体的状态预测，再由动作专家按当前观察和本体特征自适应融合，输出整段全身动作。训练联合监督动作与本体状态。

### 方法流程图

```mermaid
flowchart TD
  CAM["当前视觉与语言"] --> VLM["VLM 编码"]
  VLM --> CACHE["缓存紧凑查询特征"]
  STATE["本体状态与形态标签"] --> UPP["统一本体预测 UPP 与形态 MoE"]
  VLM --> UPP
  CACHE --> UPP
  VLM --> ACT
  CACHE --> ACT["自适应融合动作专家"]
  UPP --> ACT
  ACT --> ARM["臂手动作"]
  ACT --> CMD["下肢运动模式与指令"]
  CMD --> WBC["高频低层全身控制"]
```

## 评测与指标

- v3 表 1 的七项已见场景试验每项运行 12 次。HEX 的平均成功率为 79.8%，其中天工 3.0 跪姿操作 100%、清理桌面 41.7%、搬箱打包 41.7%。
- 表 2 三个长程任务的成功率分别为 53.3%、73.3%、86.7%，阶段进度分分别为 79.4、83.9、92.0。任务全部完成与中间阶段得分分别计量。
- 评测原始出处：[原文 / 项目页](https://hex-humanoid.github.io/)（见上方「核心信息」表「论文/项目」一行）。
- 横向评测对照请回到 [分类 hub](../overview/loco-manip-161-category-02-upper-body-interface.md) 与 [技术地图](../overview/humanoid-loco-manip-161-papers-technology-map.md)。

## 结论

**HEX 的题眼是 humanoid-aligned experts 与 cross-embodiment：策展视角强调它在保留 VLM 语义理解的同时补上机器人状态与动作头，不让规划停在语言层。**

- 按本体检查观测状态、形态标签、动作尺度和关节映射。训练时联合学习的本体状态与策略动作采用不同监督。
- 工程侧有明确入口：本页关系区给出官方仓 [Open-X-Humanoid/HEX](https://github.com/Open-X-Humanoid/HEX) 与机构生态页 [X-Humanoid](./x-humanoid.md)，比纯索引条目多一条可复现路径。
- 本条目为 **清单坐标**（038/161 · 02 上半身中心控制与移动操作接口，北京人形机器人创新中心等，2026-05-19）：cross-embodiment 的实际迁移代价与量化指标以原文 PDF / 项目页为准；单篇工作不自动解决底层 WBC 鲁棒性。

## 原文核对

§3.1 的高层直接预测臂手动作，同时向低层 RL 整体控制器输出模式和运动命令。短查询缓存由当前编码器生成，给 UPP 与动作头使用。表 3 未见玩具的 SR 从 0% 提至 66.7%，来自固定后训练设置下的预训练对照。

[2604.07993v3 PDF](https://arxiv.org/pdf/2604.07993v3) 的§§3–4，表 1–2，跨本体训练与消融。HEX 由 VLM 生成紧凑查询并缓存给 UPP 与动作头，形态感知 MoE 在 UPP 中建模本体状态，适配融合的动作头预测全身动作。论文分别评测天工 2.0 与 3.0、长程任务的成功率和阶段进度。详见[原文归档](../../sources/papers/loco-manip-161-038-hex_arxiv_2604_07993.md)。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as deploy_server.sh
  participant Z as ZMQHEXPolicyServer
  participant C as 客户端
  participant M as HEX
  S->>Z: 加载检查点并启动服务
  C->>Z: 发送 get_action 与观测
  Z->>M: 预处理并 predict_action
  M->>Z: 返回反归一化的动作块
  Z->>C: 序列化回复
```

作者开放 ZMQ 部署服务。图覆盖模型服务器，机器人硬件执行由应用客户端处理。

> 核对依据（2026-12-08）：[`Open-X-Humanoid/HEX@41116651`](https://github.com/Open-X-Humanoid/HEX/tree/41116651e80861707cab7e50451c32496348a0b2) 的 [`scripts/deploy_server.sh`](https://github.com/Open-X-Humanoid/HEX/blob/41116651e80861707cab7e50451c32496348a0b2/scripts/deploy_server.sh)、[`deployment/run_hex_server.py`](https://github.com/Open-X-Humanoid/HEX/blob/41116651e80861707cab7e50451c32496348a0b2/deployment/run_hex_server.py)、[`hex/model/framework/HEX.py`](https://github.com/Open-X-Humanoid/HEX/blob/41116651e80861707cab7e50451c32496348a0b2/hex/model/framework/HEX.py)。

## 工程实践

分开报告本体迁移与同本体训练效率，核对模型标签、状态/动作统计量和目标本体控制接口。

## 常见误区与局限

1. 161 篇策展条目提供 **地图坐标**；量化 benchmark 与实机指标以原文 PDF / 项目页为准。
2. Loco-manip 单篇工作不自动解决 **底层 WBC 鲁棒性**；须与运控/接触控制对照。

## 关联页面

- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

- [策略优化](../methods/policy-optimization.md) — 延伸阅读，了解策略学习的优化目标。

## 与其他页面的关系

- 技术地图：[humanoid-loco-manip-161-papers-technology-map.md](../overview/humanoid-loco-manip-161-papers-technology-map.md)
- 分类 hub：[loco-manip-161-category-02-upper-body-interface.md](../overview/loco-manip-161-category-02-upper-body-interface.md)
- 机构生态：[X-Humanoid](./x-humanoid.md)（官方仓 [Open-X-Humanoid/HEX](https://github.com/Open-X-Humanoid/HEX)）
- 原始 source：[loco_manip_161_survey_038_hex.md](../../sources/papers/loco_manip_161_survey_038_hex.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/loco-manip-161-038-hex-project.md)
- [原文归档](../../sources/papers/loco-manip-161-038-hex_arxiv_2604_07993.md)
- [HEX 源码归档](../../sources/repos/hex.md)（<https://github.com/Open-X-Humanoid/HEX>）

- [loco_manip_161_survey_038_hex.md](../../sources/papers/loco_manip_161_survey_038_hex.md) — 161 篇策展摘录
- [humanoid_loco_manip_161_catalog.md](../../sources/papers/humanoid_loco_manip_161_catalog.md)
- [wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_loco_manip_161_survey.md)

## 推荐继续阅读

- [Loco-Manipulation 任务页](../tasks/loco-manipulation.md)
