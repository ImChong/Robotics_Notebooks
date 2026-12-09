---
type: overview
tags: [overview, survey, embodied-ai, egocentric-vision, contact-rich, vla, technology-map]
status: complete
updated: 2026-12-09
related:
  - ../entities/paper-dreamhand.md
  - ../entities/paper-video2door-traversal.md
  - ../entities/paper-roman-flow.md
  - ../entities/paper-adapt.md
  - ../entities/paper-pvra.md
  - ../entities/paper-cotograsp.md
  - ../entities/paper-goag.md
  - ../entities/paper-fer-ros2-panda-stack.md
  - ../entities/paper-latent-actions-matter.md
  - ../entities/paper-orthoskillvla.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ../methods/vla.md
  - ./wam-vla-cross-embodiment-9-papers-technology-map.md
sources:
  - ../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
  - ../../sources/raw/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
original:
  - ../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md
summary: "依据具身智能小站 2026-08-22 十篇盘点，把近期工作读成人类视频→动作数据、仿真与控制上机、接触几何操作、VLA/潜动作持续适配四组。"
---

# 视频–接触–控制：10 篇论文的阅读坐标 / Video, Contact, and Control: A Reading Map of Ten Papers

> **本页定位**：为 [具身智能小站 · 10 篇盘点](https://mp.weixin.qq.com/s/EmC4gNgcQdPX34vxy-qSVQ)（2026-08-22）提供 **按四类问题组织的阅读坐标**；不复述每篇方法细节。姊妹近期盘点见 [世界模型与真实执行（2026-08-19）](./world-model-exec-10-papers-technology-map.md)、[接触–预测–适应（2026-08-18）](./contact-predict-adapt-10-papers-technology-map.md)、[WAM / VLA / 跨本体（2026-08-28）](./wam-vla-cross-embodiment-9-papers-technology-map.md)。

## 一句话定义

这张地图将十篇论文按它们解决的工程瓶颈分为四组：从视频提取动作、将仿真与控制接入真机、建模接触与装配关系、更新已有策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VDM | Video Diffusion Model | DreamHand 重用的视频扩散骨干 |
| LAM | Latent Action Model | 无标注视频紧凑动作代理 |
| VLA | Vision-Language-Action | 视觉-语言-动作大模型 |
| R2S2R | Real-to-Sim-to-Real | Video2DoorTraversal 单视频门孪生管线 |
| ROS 2 | Robot Operating System 2 | FER Panda 现代中间件栈 |

## 为什么重要

- 公众号把 10 篇放在「视频、接触、控制、VLA 持续学习」同一叙事里。
- 站内已有 loco-manip、灵巧操作、VLA 页面；这张地图把 10 篇与它们放在一起对照。
- 十篇论文各有独立详情，不必用盘点替代论文原文；AdaPT 复用已有节点。

## 流程总览

```mermaid
flowchart TB
  subgraph V["人类视频 → 动作表征"]
    DH["DreamHand 双手轨迹"]
    LA["Latent Actions 41 项实证"]
  end
  subgraph D["仿真与控制上机"]
    VD["Video2DoorTraversal 穿门"]
    AD["AdaPT 人形网球"]
    FR["FER ROS 2 Panda 栈"]
  end
  subgraph C["接触几何与装配"]
    PV["PVRA 装配依赖"]
    CT["CoToGrasp 接触拓扑"]
    GO["GOAG 物体无关抓取"]
  end
  subgraph L["VLA 持续适配"]
    RF["RoMAN-Flow 离线 RL"]
    OS["OrthoSkillVLA 技能子空间"]
  end
  Q["先定位当前瓶颈"] --> V
  Q --> D
  Q --> C
  Q --> L
```

## 分组索引

### 人类视频 → 可学习动作表征

| # | 论文 | 开源（入库日） | 详情 |
|---|------|----------------|------|
| 01 | DreamHand | 仓已建，代码/权重待发布 | [paper-dreamhand](../entities/paper-dreamhand.md) |
| 09 | What Matters for Latent Actions | GitHub + HF | [paper-latent-actions-matter](../entities/paper-latent-actions-matter.md) |

### 仿真、跟踪与控制接口上机

| # | 论文 | 开源（入库日） | 详情 |
|---|------|----------------|------|
| 02 | Video2DoorTraversal | Code Coming soon | [paper-video2door-traversal](../entities/paper-video2door-traversal.md) |
| 04 | AdaPT | **复用** 部分开源 | [paper-adapt](../entities/paper-adapt.md) |
| 08 | FER ROS 2 Panda 栈 | 站点演示；代码待发布 | [paper-fer-ros2-panda-stack](../entities/paper-fer-ros2-panda-stack.md) |

### 接触几何、装配与灵巧抓取

| # | 论文 | 开源（入库日） | 详情 |
|---|------|----------------|------|
| 05 | PVRA | 训练/评测已开 | [paper-pvra](../entities/paper-pvra.md) |
| 06 | CoToGrasp | 项目页未开源 | [paper-cotograsp](../entities/paper-cotograsp.md) |
| 07 | GOAG | 项目页未开源 | [paper-goag](../entities/paper-goag.md) |

### 策略学习与 VLA 持续适配

| # | 论文 | 开源（入库日） | 详情 |
|---|------|----------------|------|
| 03 | RoMAN-Flow | 官方仓库与部分 HF 权重；覆盖范围见详情 | [paper-roman-flow](../entities/paper-roman-flow.md) |
| 10 | OrthoSkillVLA | 训练与仿真评测入口；包括 LIBERO 连续技能 | [paper-orthoskillvla](../entities/paper-orthoskillvla.md) |

## 综合观察（策展）

1. **视频侧**：扩散模型既可生成像素，也可当 **几何记忆**（DreamHand）；潜动作则需 **统一实验设置** 才能指导 VLA 初始化（Latent Actions）。
2. **上机侧**：单视频 **仿真孪生**（穿门）与 **速度自适应跟踪**（网球）解决不同时间尺度的 sim2real；**基础栈可靠性**（Panda ROS 2）是上层研究的乘法器。
3. **接触侧**：装配依赖（PVRA）与接触拓扑/物体无关抓取（CoToGrasp/GOAG）把泛化问题从「认物体」推进到「理解关系与功能意图」。
4. **学习侧**：离线 RL 要同时保住 **似然可处理性** 与 **部署延迟**（RoMAN-Flow）；VLA 持续学习要 **分组件约束**（OrthoSkillVLA）。

## 工程实践

| 卡在哪里 | 优先读 | 先验证什么 |
|---|---|---|
| 无标注视频多，带动作示范少 | DreamHand、What Matters for Latent Actions | 先测遮挡下的轨迹误差，再用相同机器人数据量比较下游成功率。手部轨迹恢复是数据中间产物，不等于学出了可执行策略。 |
| 仿真有效，上机振动、跟踪误差或保护停机 | Video2DoorTraversal、AdaPT、FER ROS 2 Panda 栈 | 固定任务，记录传感器到控制器的时间戳、指令频率与抖动，以及真机失败原因；不要只看仿真成功率。 |
| 已定位目标，但抓不稳或装配顺序易错 | PVRA、CoToGrasp、GOAG | 按未见物体、装配阶段与接触失败类型拆分评测，区分位姿误差与完整任务成功率。 |
| 既有日志可用，或新技能上线后旧技能回退 | RoMAN-Flow、OrthoSkillVLA | 离线后训练保持日志、数据切分和评测协议一致；持续学习同时记录新旧技能成绩。部署另测策略生成耗时与闭环节拍。 |

## 局限

- 四组是阅读入口，不是已经串联验证的机器人系统；Mermaid 不表示论文之间存在依赖或集成。
- 入库时的开源状态只是快照；仓库存在、训练和评测入口公开、权重齐全、完整真机可复现是不同结论。
- 几何误差、仿真成功率、真机成功率和单步推理延迟不能拼成榜单。把平台、任务、测试规模与指标口径带回各论文对照。

## 关联页面

- [Manipulation](../tasks/manipulation.md)
- [Loco-Manipulation](../tasks/loco-manipulation.md)
- [VLA](../methods/vla.md)
- [Macrodata Egocentric Hand-Action](../methods/macrodata-egocentric-hand-action.md)
- [Online vs Offline RL](../comparisons/online-vs-offline-rl.md)

## 参考来源

- [具身智能小站 10 篇盘点（2026-08-22）](../../sources/blogs/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)
- [RoMAN-Flow 原文归档与实验核对](../../sources/papers/roman_flow_arxiv_2608_20208.md)
- [原始抓取](../../sources/raw/wechat_embodied_station_video_contact_control_10_papers_2026-08-22.md)

## 推荐继续阅读

- [AdaPT（复用节点）](../entities/paper-adapt.md)
- [世界模型与真实执行 10 篇技术地图](./world-model-exec-10-papers-technology-map.md)
