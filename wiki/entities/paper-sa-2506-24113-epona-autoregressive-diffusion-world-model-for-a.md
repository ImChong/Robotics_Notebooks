---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2506.24113"
venue: "arXiv 2025"
code: https://kevin-thu.github.io/Epona/
summary: "Autoregressive diffusion world model for autonomous driving."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_24113_epona-autoregressive-diffusion-world-mod.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2506-24113-epona-autoregressive-diffusion-world-model-for-a_arxiv_2506_24113.md
  - ../../sources/repos/kevin-thu-epona.md
  - ../../sources/sites/sa-2506-24113-epona-autoregressive-diffusion-world-model-for-a-project.md
original:
  - ../../sources/papers/sa-2506-24113-epona-autoregressive-diffusion-world-model-for-a_arxiv_2506_24113.md
authors:
  - "Kaiwen Zhang"
  - "Zhenyu Tang"
  - "Xiaotao Hu"
  - "Xingang Pan"
  - "Xiaoyang Guo"
  - "Yuan Liu"
  - "Jingwei Huang"
  - "Li Yuan"
  - "Qian Zhang"
  - "Xiao-Xiao Long"
  - "Xun Cao"
  - "Wei Yin"
institutions: [horizon-robotics, ntu, hkust, tencent, pku, nju, tsinghua]
---

# Epona

**Epona: Autoregressive Diffusion World Model for Autonomous Driving** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 429/571** 篇，分组 **82 Autonomous Driving**。

> 署名核对（2027-01-02）：[arXiv:2506.24113v1 作者元数据](https://arxiv.org/abs/2506.24113v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2506.24113v1) 中明确匹配的已注册机构：Horizon Robotics、Nanyang Technological University、Hong Kong University of Science and Technology、Tencent、Peking University、Nanjing University、Tsinghua University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Autoregressive diffusion world model for autonomous driving.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Autoregressive diffusion world model for autonomous driving.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["历史前视图像 {O_t}"] --> ENC["DCAE 编码器（冻结）→ 紧凑潜变量 Z_t"]
    ACT["历史轨迹 {a_t-1→t}"] --> MST
    ENC --> MST["Multimodal Spatiotemporal Transformer (MST)<br/>交错：多模态空间注意力层 + 因果时间注意力层"]
    MST --> F["最后一帧潜表示 F<br/>（历史上下文）"]
    F --> TD["TrajDiT（小型 Diffusion Transformer）<br/>去噪生成未来轨迹 a_T→T+n（策略 π）"]
    F --> VD["VisDiT（Next-frame Diffusion Transformer）<br/>额外 modulation 分支接收动作 a_T→T+1"]
    TD -->|"模型预测动作"| VD
    UA["用户给定动作（可控生成）"] -.-> VD
    VD --> DEC["Temporal-aware DCAE Decoder<br/>解码下一帧 Ô_T+1"]
    DEC -->|"自回归：作为新历史帧"| OBS
    LOSS["训练：Rectified Flow 损失<br/>L = L_traj + L_vis<br/>Chain-of-Forward：每 10 步多次前向，<br/>用单步估计的去噪 latent 作为后续帧条件"] -.-> MST
```

图依据：论文 §3.1–3.5 / Fig.2（整体框架）、Fig.4（Chain-of-Forward 训练）、Eq.2–7；§4.1 的训练设定（每 10 步 Chain-of-Forward）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 429/571 |
| 分组 | 82 Autonomous Driving |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.24113> |
| 代码/项目 | <https://kevin-thu.github.io/Epona/> |

## 核心机制（归纳）

Epona 在同一潜变量块中联合预测场景和自车轨迹，随后用相对位姿和潜变量滑窗推进下一次预测。

## 评测与指标

表 1 的 nuScenes FVD 为 82.8，Vista 为 89.4。表 2 在 RTX 4090 上显示 10 步时轨迹支路约 0.03 s、视觉支路约 0.3 s，两个数字均未计共享约 0.02 s 的主干。表 5 取消联合预测训练，NAVSIM PDMS 由 86.2 降至 78.1。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

联合训练带来的规划收益可从 NAVSIM 消融中观察。

- 分别保存使用真实轨迹和模型自预测轨迹的配置。
- 对照不同去噪步数时单列共享主干耗时。
- 用驾驶规划指标和视频分布指标分别验收。

## 原文核对

通读正文第 1–5 节、表 1–8、图 1–10 和附录 A–C。

[论文 PDF](https://arxiv.org/pdf/2506.24113v1) · [原文归档](../../sources/papers/sa-2506-24113-epona-autoregressive-diffusion-world-model-for-a_arxiv_2506_24113.md)

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as test_nuplan.py
  participant D as NuPlan DataLoader
  participant V as VAETokenizer
  participant M as TrainTransformersDiT
  S->>D: 读取测试图像与旋转矩阵
  S->>V: 编码起始条件帧
  S->>M: step_eval 接收滑窗潜变量和相对位姿
  M->>S: 返回新帧潜变量并更新滑窗
  S->>V: 成组解码潜变量并保存帧与视频
```

公开 nuPlan 测试脚本用真实轨迹作条件，明确设置 self_pred_traj=False。图覆盖此开环视频生成路径。

> 核对依据（2026-12-09）：[`Kevin-thu/Epona@69b24c55`](https://github.com/Kevin-thu/Epona/tree/69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68) · [`README.md`](https://github.com/Kevin-thu/Epona/blob/69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68/README.md)、[`scripts/test/test_nuplan.py`](https://github.com/Kevin-thu/Epona/blob/69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68/scripts/test/test_nuplan.py)、[`models/model.py`](https://github.com/Kevin-thu/Epona/blob/69b24c55f5ab8b3ffde8fa55e9f833bfe64d2c68/models/model.py)。

## 工程实践

分开记录轨迹规划的调用延迟与单帧生成开销。长视频外观的定性样例不直接测量开放道路的闭环表现。

## 常见误区与局限

公开 nuPlan 示例使用真实轨迹作为条件。该路径能核对视频续写，论文中的联合轨迹预测由另外的实验配置评估。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2506-24113-epona-autoregressive-diffusion-world-model-for-a_arxiv_2506_24113.md)
- [官方源码及版本](../../sources/repos/kevin-thu-epona.md)
- [官方项目页核对](../../sources/sites/sa-2506-24113-epona-autoregressive-diffusion-world-model-for-a-project.md)
- [`sources/papers/sun_awesome_wm_2506_24113_epona-autoregressive-diffusion-world-mod.md`](../../sources/papers/sun_awesome_wm_2506_24113_epona-autoregressive-diffusion-world-mod.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.24113>
- [arXiv PDF](https://arxiv.org/pdf/2506.24113)：已通读方法部分（实验与附录以略读为准）：§3 Method（§3.1–3.5）、§4.1 实现细节

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.24113)
