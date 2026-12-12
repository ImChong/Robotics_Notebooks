---
type: entity
tags:
  - paper
  - robotics
status: complete
updated: 2026-12-12
project_id: autophyx
arxiv: "2610.29517"
project: https://hb-pencil-zero.github.io/AutoPhyX/
related:
  - ../methods/crisp-real2sim.md
  - ../comparisons/sim2real-vs-real2sim-fine-tuning.md
original:
  - ../../sources/papers/last500-inbound-health-20261212-150.md
sources:
  - ../../sources/papers/last500-inbound-health-20261212-150.md
  - ../../sources/papers/autophyx_arxiv_2610_29517.md
  - ../../sources/sites/autophyx-project.md
summary: "以三维资产和文本为条件预测空间变化的杨氏模量、泊松比与密度体素场，供物理仿真使用。"
---

# AutoPhyX: Automatic Text-Condition Physics Property Generation

## 一句话定义

以三维资产和文本为条件预测空间变化的杨氏模量、泊松比与密度体素场，供物理仿真使用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FEM | Finite Element Method | 有限元仿真
| MPM | Material Point Method | 材料点法
| VLM | Vision-Language Model | 数据构造中的语义推理 |

## 为什么重要

比较文本条件到可仿真资产的流程时，几何可视化与物性参数分别验收。

## 流程总览

```mermaid
flowchart TD
    A["3D 物体：多视角图像"] --> B["提取 2D OpenCLIP 特征（视作 feature radiance）"]
    B --> C["固定 NeRF 密度场 σ，体渲染优化连续 3D 特征场 Φ（遮挡处被抑制）"]
    C --> D["分层 ray-casting（偶奇规则）填充内部体素，最近邻继承表面特征"]
    D --> E["3D OpenCLIP 体素网格"]
    T["文本描述"] --> TE["冻结 OpenCLIP 文本编码器 → e_text"]
    TE --> M["MLP 预测各层 γ、β"]
    M --> U["3D U-Net：FiLM 逐层调制体素特征"]
    E --> U
    U --> V["体素场：杨氏模量 E、泊松比 ν、密度 ρ"]
    V --> S["下游物理仿真（网格 / 点云 / Gaussian Splatting）"]
    subgraph DG["训练数据构造（Text2PhyX）"]
        G1["15 视角渲染 + VLM 列出部件关键词 → OpenCLIP 体素按余弦相似度分割"] --> G2["VLM 生成文本描述 + 查 MatWeb / Wikipedia / Engineering Toolbox 取参数范围并采样"]
        G2 --> G3["100 帧仿真一致性检查，失败最多重采样 5 次"]
    end
    G3 -. "文本 + 真值参数" .-> L["占据体素上的 L_phys（MSE）监督"]
    V --> L
```

图依据：论文 §3.1–3.3 / Fig. 2、Fig. 3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 北京大学、北京通用人工智能研究院、安庆师范大学 |
| 论文 | [arXiv:2610.29517](https://arxiv.org/abs/2610.29517) |
| 项目页 | [官方网站](https://hb-pencil-zero.github.io/AutoPhyX/) |

## 方法与意义

以三维资产和文本为条件预测空间变化的杨氏模量、泊松比与密度体素场，供物理仿真使用。 系统用文本调制视觉体素特征，预测随空间变化的材料参数；训练数据由可控部件分解、材料参数与文字描述构成。网格、点云或高斯表示可通过体素场对接 FEM/MPM，但结果依赖输入文本和训练分布。

## 源码运行时序图

**不适用**：项目页无法访问，尚未核实可运行官方实现。

## 实验与评测

论文报告 Text2PhyX 上 PSNR 23.421→26.012，ABO-500 上平均位移误差相对次优方法降低 20%；均为作者实验结果。

## 结论

该工作提供了值得验证的管线，但实验指标应按原始设置解读。

- 先确认输入、输出及所需资产，再评估接入成本。
- 在目标动作、材料和仿真器上独立测量效果。
- 将仿真结果用于真机前，检查物理约束与安全边界。

## 与其他工作对比

- **vs [CRISP](../methods/crisp-real2sim.md)：** CRISP 从单目视频恢复可仿真的人形运动与凸平面片场景几何，侧重 **几何与接触结构**；AutoPhyX 在已有三维资产上预测 **空间变化的材料参数场**（杨氏模量、泊松比、密度），二者可串联为「几何 → 材料」的 Real2Sim 资产链。
- **vs 实物辨识：** 文本条件预测给出的是先验估计，而非测量值；与 [Sim2Real vs Real2Sim 微调](../comparisons/sim2real-vs-real2sim-fine-tuning.md) 中用真机数据反修仿真的路线相比，它省去采集但需额外校准。

## 工程实践与局限

项目页本次无法访问，未能核实代码、权重或数据的实际开放状态；论文中 Text2PhyX 含 1700 个资产及每个 8 组标注。参数预测不等于实物测量，应用前需校准。

### 原文核对：证据与适用边界

Table 1 针对 Text2PhyX 记录渲染及物理属性估计，Table 2 单列 ABO 条件；两表不是同一批对象。

生成属性不是实测材料参数；补充部分的多采样策略也不能保证任意单次生成的动力学正确。

## 关联页面

- [相关方法](../methods/crisp-real2sim.md)
- [相关概念](../comparisons/sim2real-vs-real2sim-fine-tuning.md)

## 参考来源

- [固定版原文核对](../../sources/papers/last500-inbound-health-20261212-150.md)

- [论文归档](../../sources/papers/autophyx_arxiv_2610_29517.md)
- [项目页归档](../../sources/sites/autophyx-project.md)
- [arXiv PDF](https://arxiv.org/pdf/2610.29517)：已通读方法部分（实验与附录以略读为准）：§3.1–3.3、§4、§5 设定


## 推荐继续阅读

- [原论文](https://arxiv.org/abs/2610.29517)
