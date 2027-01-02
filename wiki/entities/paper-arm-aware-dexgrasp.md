---
type: entity
tags: [paper, dexterous-grasping, diffusion, inference-time-guidance]
status: complete
updated: 2027-01-02
arxiv: "2608.16351"
related:
  - ../tasks/manipulation.md
  - ./paper-goag.md
  - ../overview/vla-predict-grasp-9-papers-technology-map.md
original:
  - ../../sources/papers/arm_aware_dexgrasp_arxiv_2608_16351.md
sources:
  - ../../sources/papers/arm_aware_dexgrasp_arxiv_2608_16351.md
  - ../../sources/sites/arm-aware-dexgrasp-github-io.md
  - ../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md
summary: "Arm-Aware DexGrasp（arXiv:2608.16351）：推理时将臂运动学与环境 SDF 约束注入预训练手中心扩散抓取模型；1 万物体×6 场景；代码待发布。"
authors:
  - "Yongyi Jia"
  - "Yongpeng Jiang"
  - "Kangchen Lv"
  - "Yi Ren"
  - "Mingrui Yu"
  - "Xiang Li"
---

# Arm-Aware DexGrasp：推理时臂约束的灵巧抓取生成

**Arm-Aware Guided Dexterous Grasp Generation**（[arXiv:2608.16351](https://arxiv.org/abs/2608.16351)，[项目页](https://arm-aware-dexgrasp.github.io/)）将 **机械臂无关** 的灵巧手扩散抓取模型，在 **推理时** 接入臂运动学与环境 **SDF** 约束，把近可行样本引导进可行域，避免拒绝采样在强约束下的低效。

> 署名核对（2027-01-02）：[arXiv:2608.16351v1 作者元数据](https://arxiv.org/abs/2608.16351v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**把整机约束作为推理时引导，可让同一手部生成模型迁移到不同机械臂与环境——「手的姿态合理」不等于「整机动作可执行」。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDF | Signed Distance Field | 环境碰撞几何的符号距离场 |
| IK | Inverse Kinematics | 逆运动学，腕姿态可达性 |
| PD | Primal–Dual | 原对偶优化，对应引导扩散 |
| DexGrasp | Dexterous Grasping | 多指灵巧手抓取 |

## 为什么重要

- 手中心模型忽略 **臂体碰撞、工作空间边界、连续抓取效率**。
- 拒绝采样在走廊/货架等 **高障碍覆盖** 场景丢弃大量近可行样本。
- 纳入 [九篇盘点](../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md) 的「抓取回到整机可执行性」主线。

## 核心信息

| 项 | 内容 |
|----|------|
| **形式** | RA-L 2026 投稿（匿名页） |
| **手/臂** | LEAP Hand + UR5；亦报 Franka 等 |
| **评测** | 1 万物体 × 6 场景；走廊/货架/边界抓取 |
| **开源** | **待发布**（截至 2026-08-24 无 GitHub） |

## 核心原理

预训练的无机械臂抓取扩散模型保持不变；在去噪时从腕部位姿求一组逆运动学解，按可达、碰撞和参考关节姿态筛选，并通过由臂约束导出的梯度引导下一步。这样相比最后才拒绝不可行候选，搜索能主动进入可行区域。

```mermaid
flowchart LR
  pre["预训练手中心扩散模型"]
  arm["臂运动学约束"]
  env["环境 SDF"]
  guide["闭式梯度引导去噪"]
  out["可行抓取+臂构型"]
  pre --> guide
  arm --> guide
  env --> guide
  guide --> out
```

三类约束闭式梯度：**碰撞避免**、**手部可达性**、**关节接近度**（连续抓取效率）。

## 源码运行时序图

**不适用** — 截至 **2026-08-24** 无可运行官方代码。

## 工程实践

以实际臂—手组合、环境几何和初始关节姿态生成候选，区分局部 IK 可行与整条轨迹可行。真机使用 UR5、LEAP Hand、Azure Kinect 与 cuRobo 验证到预抓取的运动；从 40 个样本中挑可行且预测得分最高的 10 个执行。

## 实验与评测

表 VI 以每物体 10 个已筛选候选计：八物体在窄道 66/80、货架 74/80。表 V 的约束满足与仿真抓取指标另计，在 Fig. 3(c) 的比较中其联合可行率 74.76%，低于 PSR 的 79.68%，但降低关节参考距离误差且联合成功率 37.72% 高于 31.07%。

## 结论

**灵巧抓取部署应把臂与环境约束前移到生成阶段，而非执行后过滤。**

1. **引导 ≡ 联合优化** — 梯度引导扩散采样等价于手姿+臂构型联合优化。
2. **闭式约束** — 碰撞/可达/关节接近度均有解析梯度。
3. **强约束增益大** — 走廊/货架场景优势最明显。
4. **跨臂迁移** — 预训练手模型可复用，换臂不重训抓取网络。
5. **待开源** — 复现需跟踪 RA-L 录用后代码。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| 拒绝采样 | 低效丢弃近可行样本；本文修正 |
| 臂+手联合训练数据 | 泛化受限于训练臂；本文推理时接入 |
| [GOAG](./paper-goag.md) | 物体无关接触流形；本文强调 **臂可行性** |

## 局限与风险

小范围实验依赖可靠点云与碰撞模型，拿到可行腕点并不保证可以运动到该点或接触稳定；离散 IK 解切换存在不连续性。真机数字是已挑选候选执行率，不是完整流水线每次请求的成功率。

## 关联页面

- [Manipulation](../tasks/manipulation.md)
- [Manipulation](../tasks/manipulation.md)
- [GOAG](./paper-goag.md)
- [SDF：有向距离场](../concepts/sdf.md) — 环境避障 SDF 约束基础概念
- [VLA·预测·抓取 9 篇技术地图](../overview/vla-predict-grasp-9-papers-technology-map.md)

## 参考来源

- [arm_aware_dexgrasp_arxiv_2608_16351](../../sources/papers/arm_aware_dexgrasp_arxiv_2608_16351.md)
- [arm-aware-dexgrasp-github-io](../../sources/sites/arm-aware-dexgrasp-github-io.md)
- [具身智能小站 9 篇盘点（2026-08-24）](../../sources/blogs/wechat_embodied_station_9_papers_vla_predict_grasp_2026-08-24.md)

## 推荐继续阅读

- [arXiv:2608.16351](https://arxiv.org/abs/2608.16351)
- [项目页](https://arm-aware-dexgrasp.github.io/)
