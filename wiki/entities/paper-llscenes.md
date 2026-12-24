---
type: entity
title: "LLScenes：智能体从现实扫描构建可编辑三维场景 / Agentic 3D Scene Modeling"
project_id: llscenes
arxiv: "2612.34577"
project: https://lllab.org/project/llscenes
tags: [paper, real2sim, 3d, dataset, simulation]
status: complete
updated: 2026-12-23
summary: "通过多视图对照与人工验收，将真实室内外扫描重建为可编辑 Blender 场景；提供相机轨迹与几何外观资产，物理属性仍需验收。"
sources:
  - ../../sources/papers/llscenes-arxiv-2612-34577.md
  - ../../sources/repos/llscenes.md
  - ../../sources/datasets/llscenes.md
original:
  - ../../sources/papers/llscenes-arxiv-2612-34577.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-cosit.md
---

# LLScenes：智能体从现实扫描构建可编辑三维场景

[论文](https://arxiv.org/abs/2612.34577) · [项目页](https://lllab.org/project/llscenes) · [公开说明仓库](https://github.com/lllab-org/llscenes) · [数据集（申请访问）](https://huggingface.co/datasets/lllab/LLScenes)

## 一句话定义

LLScenes 用 Coding Agent 逐场景编写 Blender 模型，再以源图像、偏移视角和完整相机轨迹反复验证，形成可编辑而非只可重渲染的三维资产数据集。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RGB | Red Green Blue | 彩色图像 |
| PSNR | Peak Signal-to-Noise Ratio | 图像重建信噪度 |
| SSIM | Structural Similarity Index Measure | 图像结构相似度 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知图像距离 |

## 为什么重要

对于机器人数字孪生，单独编辑家具和运动部件更有意义；但是视觉逼真度、几何尺寸和动态接触是三个不同的验收层次。该数据集可作前两层的输入，而不是现成的物理交互 benchmark。

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Yuheng Liu、Yuelin Xin、Baihan Yang、Chen Wang、Xin Lin、Tiexin Li、Xinke Li |
| 研究机构 | 加州大学尔湾分校（UC Irvine）；加州大学圣迭戈分校（UC San Diego）；宾夕法尼亚大学（University of Pennsylvania）；LLLab |
| 发表 | 2026-12-21，arXiv v1 |
| 数据许可 | LLLab Research License 1.0；非商业研究，商用需书面许可 |
| 开放范围 | 公开 README 和许可证；数据需申请，未见完整建模流水线 |
| 重定向就绪度 | 数据记录静态场景资产和相机视角。机器人动作重定向需要另行提供示范轨迹。 |

## 核心机制

- 用 DL3DV、ScanNet++ 的已知相机内外参构建统一坐标中的显式 mesh；作者使用 Codex + GPT-6.3 Astra，xhigh，平均模型推理成本约 10 美元/场景。
- 从均匀采样图、遮挡与可选逆深度估计布局，写 Blender Python 生成几何、材质、灯光；主结构必须显式建模，禁止直接用整帧投影或深度切片代替几何。
- 至少两轮 Cycles 预览，典型每轮 8 个原始视图 + 3 个偏移视图；全序列渲染后按最大 RGB 平均绝对误差定位最差帧，对比修订。逐帧校验相机位姿、焦距、输出顺序，每个场景人工观看完整序列审查。

### 流程总览

```mermaid
flowchart LR
  obs["多视图图像 + 相机内外参"] --> agent["Coding Agent 布局与 Blender 脚本"]
  agent --> mesh["显式网格、材质、灯光"]
  mesh --> preview["原始和偏移视角渲染"]
  preview --> check["对照源照片与几何空洞"]
  check -->|修订| agent
  check -->|通过| full["完整相机路径渲染"]
  full --> review["完整序列人工审核"]
  review --> dataset["scene.blend + GLB + track.json + 视频"]
```

## 评测与指标

| 评测对象 | 作者报告 | 口径 |
|---|---|---|
| 数据规模 | 2,000 场景，约 140 万视图，190 万 mesh parts，24 亿面，估计 7.5 万实例 | 1,000 室内 + 1,000 室外 |
| ScanNet++ 输入视角 | PSNR 17.96 dB，SSIM 0.70，LPIPS 0.28 | 1,055,371 帧、1,000 场景，810×540；先按景平均后同权计算 |
| ScanNet++ 公共扫描 | 单向 scan-to-model 2.02 cm；5 cm 内深度一致率 77.80% | 951 场景，采样每景十万点；最多八个 DSLR 全景位置 |
| DL3DV | PSNR 15.35 dB，SSIM 0.41，LPIPS 0.38，AbsRel 0.31，法线误差 33.11° | 官方仓库质量图说明 |

## 与 SimNet++ 的比较口径

论文图 5 的 SimNet++ 参照采用不同的留出照片与扫描机位（九个验证场景），不能直接当同协议优劣比较。没有动力学、导航或真机操作通过率。

## 工程实践

先检查 `track.json` 记录的相机参数和坐标，进入 `scene.blend` 后检验关键尺寸、是否存在悬浮薄片及物体可分离性，再独立定义碰撞、质量、惯量、关节范围和阻尼，做交互验收。GLB 是静态导出。多视图 RGB、深度、法线及物体 ID 可在同一相机生成配对图。

### 源码运行时序图

**不适用**：官方仓库当前只有 README 和许可证，未发布建模、训练或仿真执行入口；数据卡定义文件组织，下载受申请限制，本次未进入 gated 文件或运行 Blender。

## 局限与风险

论文只系统评价静态几何和外观；部分门含转轴不意味着具有质量、惯量、摩擦和关节动力学。不是 2,000 个可直接物理交互的数字孪生。

## 结论

**LLScenes 是面向可编辑场景重建的资产上游**。机器人使用者必须分开验证外观匹配、几何尺度及物理交互，避免用静态图像指标替代真实接触证据。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [CoSiT：物理代理与真实外观分离](./paper-cosit.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [论文全文归档](../../sources/papers/llscenes-arxiv-2612-34577.md)
- [仓库归档](../../sources/repos/llscenes.md)
- [数据集归档](../../sources/datasets/llscenes.md)

## 推荐继续阅读

[论文 §3–4](https://arxiv.org/html/2612.34577v1) 与 [数据卡](https://huggingface.co/datasets/lllab/LLScenes)。
