---
type: entity
project_id: spatial-coding-first-exam
title: Spatial Coding First Exam
arxiv: "2612.39846"
project: https://ganwanshui.github.io/Spatial-Coding-First-Exam/
code: https://github.com/GANWANSHUI/Spatial-Coding-First-Exam
tags: [paper, benchmark, spatial-intelligence, 3d-reconstruction, metric-depth, real2sim2real, vlm]
status: complete
updated: 2026-12-26
summary: "统一120真实场景与六数据集度量空间原生VLM代码重建评测；从单未标定RGB估计相机并生成Blender程序，Astra 6.3 Max总体79.51、δ1 92.95%，官方评测与参考表可复算；另验证仿真动作回放和Franka三桌面任务。"
original: ../../sources/papers/spatial_coding_first_exam_arxiv_2612_39846.md
sources:
  - ../../sources/papers/spatial_coding_first_exam_arxiv_2612_39846.md
  - ../../sources/repos/spatial-coding-first-exam.md
  - ../../sources/sites/spatial-coding-first-exam.md
related:
  - ./paper-mage.md
  - ./paper-agentic-real2sim.md
  - ./paper-3dcodeverse.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/embodied-agent-benchmarking.md
---

# Spatial Coding First Exam：能否让 VLM 写出真实米制空间的 Blender 程序？

## 一句话定义

给定真实图像，VLM不依赖外部深度模型、分割器或检索资产，自主用代码构造米制三维场景和相机，再以统一几何、语义、外观指标评估，并独立测试从重建场景规划到原仿真/真机回放。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SCFE | Spatial Coding First Exam | 度量空间代码重建基准 |
| VLM | Vision-Language Model | 视觉语言模型 |
| AbsRel | Absolute Relative Error | 深度绝对误差除GT深度的像素均值 |
| δ1 | Threshold accuracy | 最大深度比值小于1.25的有效像素比例 |
| mIoU | mean Intersection over Union | 类别交并比均值 |
| 3D PE | 3D Point Error | 同一像素对应可见点度量距离 |
| CD | Chamfer Distance | 双向最近邻表面距离 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知图像距离 |

## 为什么重要

对于机器人，把3D场景写成可执行代码意味着可以编辑、检查尺度、生成碰撞几何并尝试规划。视觉逼真不等于物理尺寸正确，更不等于动作执行成功。基准明确区分视觉重建、规划验收、物理回放三层。

## 核心原理

```mermaid
flowchart LR
  A["单 RGB 或标定三视图"] --> B["VLM 推断米制尺寸与相机"]
  B --> C["Blender program 与语义 ID"]
  C --> D["隔离 CPU 渲染"]
  D --> E["RGB 预览反馈"]
  E --> B
  D --> F["最后有效可执行场景"]
  F --> G["离线深度、语义、RGB评分"]
  H["仅评估器可见 GT 与 mask"] --> G
  F --> I["另行物理规划与原环境回放"]
```

1. 120真实场景、六源各20（道路KITTI2015/nuScenes；室内ScanNet/ScanNet++；桌面YCB-Video/GraspNet），每target保存5图共600。输入4种：单未标定、单标定、三窄、三宽标定；视图排序、类别词表、光学轴右下前与米制单位明确，不提供GT深度/语义给VLM。
2. VLM写程序、程序构造网格/材质/灯光并估计K；禁止输入RGB投影当纹理、外部资产/感知器。Blender执行并返回RGB预览、失败原因，最后有效build盲评，不用GT尺度对齐。
3. 单图绝对尺度存在歧义。相机高、台面高或熟悉纸盒宽可成为视觉“尺”；若平面 n·X=d，射线 r 推出 X=d*r/(n·r)。杯底与相机垂向距0.480m时，桌高先验+0.05m使深度约−10.4%。这是可编辑的代码假设，非实际测量，也不代表访问VLM内部思维。
4. Overall对每数据集分别计算几何G=0.5×(δ1+1/(1+AbsRel))、语义S=mIoU、外观A=0.5×(clip(SSIM)+clip(1−LPIPS))，六数据集等权取100×(0.5G+0.25S+0.25A)。GT有效而预测缺失仍计错误；mIoU先合并类别TP/FP/FN。3D PE及CD只算共同可见表面且用各自K，必须伴随coverage，不计入Overall。

## 工程实践

### 已开放的输入、评分和可复现范围

| 功能 | 发布接口 |
|---|---|
| 场景文件 | build_scene.py、camera_estimate.json（无标定）、semantic_id、scene.blend |
| 预览 | Blender 4.5.3 LTS CPU Cycles 8samples、2threads |
| 公开数据 | frozen index 120×5；三场景12程序，GraspNet和nuScenes自带输入/参考，ScanNet++需获授权 |
| 实际评估 | `python -m scfe generate/score/replay`；完整批量用scfe.benchmark |
| 复算总分 | `python tools/overall.py` 纯标准库，无需模型账号 |

核对固定代码9核心Python AST/sha及完整120结果CSV/索引/summary。实际跑作者overall脚本得79.51，120场ID完全匹配，每数据集20；缺失深度、无效语义、视线长度转z等9项原始CPU检查通过。未重渲染Blender（本地4.3.2与指定4.5.3不同），未跑API或真实硬件模型。官方代码Apache-2.0不等于所有数据同许可，ScanNet/ScanNet++必须遵循接收与分发授权。

发布程序默认模型主动停止且连续3次无效则中止；trial默认8轮。HTTP/Codex JSON代码模式与论文执行shell模式存在边界区别，代码执行隔离且不看GT，但不能把公开sandbox称无风险。

## 评测与结果

| 指标 | GPT-6.3 Astra Max | 比较口径 |
|---|---|---|
| Overall | 79.51/100 | GPT-6 Astra Max68.14，12配置 |
| AbsRel | 0.0824 | DA3 0.1615，作者−48.95% |
| δ1 | 92.95% | DA3 74.08%，+18.87pp |
| 3D PE / CD | 1.155m / .373m | coverage99.9414%，非Overall项 |
| mIoU / SSIM / LPIPS | 68.34% / .5473 / .2617 | 6数据集等权 |
| 用时与成本 | 78.9分钟/场、估算$10.87/场 | 1.115M记录tokens/场，100/120完整；价格历史快照 |

UniDepthV2在道路94.4%、室内97.6%的δ1高于Astra86.7%、95.2%；Astra桌面96.9% vs DA3 74.5%。不是所有场景更优，也非实时深度模型。GraspNet 3D PE .022m而nuScenes4.322m，需结合任务尺度判断误差。

标定单视/三窄/三宽是同GPT-6 Astra High受控消融：δ1 60.3/71.3/75.5%、AbsRel .301/.208/.184；宽比窄+4.2pp CI[.7,7.9]，GraspNet增益最大；其他指标不一致改善。无标定结果仅描述参考，不作控制比较。

### 仿真验证与真实机械臂（不同于120场景）

```mermaid
flowchart TD
  A["原环境或观测"] --> B["RGB 或深度辅助重建"]
  B --> C["在重建场景中搜索规划"]
  C --> D{"规划检查通过"}
  D -->|否| F["端到端失败"]
  D -->|是| E["冻结轨迹，重置原环境回放"]
  E --> G["判断任务完成"]
```

| Sim2Sim2Sim | RGB直接 | RGB重建 | 深度辅助重建 | 原几何Oracle |
|---|---:|---:|---:|---:|
| 道路 | 11/15 | 12/15 | 14/15 | 15/15 |
| 室内 | 4/15 | 5/15 | 9/15 | 15/15 |
| 桌面 | 2/15 | 5/15 | 7/15 | 14/15 |

5场景×3试验×4条件×3域=180次。桌面深度辅助AbsRel .00199、δ1 99.94%仍仅7/15；语义几何准确也不保证规划、控制及接触成功。R3室内窗外AbsRel改善而全mask误差微增，两个方法诊断回放皆3/3，只有深度辅助通过规划（端到端0→3/3）。

Franka 两个标定RGB外部与腕部视图。橙、橙+苹果两种方法均做成，固定重建/规划9 calls执行前、0执行中；两水果记录tokens 173101 vs online321762（−46.2%）。倒水固定计划成功，两个online RGB试验未做成（抓握过高、跟踪误差及视线遮挡）；固定计划没有推理调用并不等于底层控制开环。没有足够重复数估计可靠性，也不代表全部公开可复现实机。

## 对比与选型

| 方案 | 重点 |
|---|---|
| SCFE | 原生VLM直接写米制场景代码，统一盲评，无外部模型 |
| MAGE | 通过物体尺度先验进行度量几何估计 |
| 3DCodeVerse | 针对3D程序生成/理解的任务而非此米制真实场景协议 |
| Agentic Real2Sim | 带物理模拟的机器人交互重建和策略验证，非专门原生VLM基准 |

## 结论

通过代码重建让度量尺度假设显式化，很适合做重建—规划—回放的分析。但最强VLM仍不能取代实时深度传感和物理验证；应先用深度或标定消除关键尺度歧义，再分别评估规划和真实执行。

## 局限与风险

- 静态场景，不建模门铰链等关节参数；看不见的表面无法由可见点指标验证。
- 模型训练数据重合未排除，API用时/成本不等同实时推理，部分usage缺失；完整数据需遵守各原数据许可。
- 深度改善并不单独证明操作成功的因果机制；真实三任务试验量少、硬件条件差异，公开repo没有完整真实机器人规划和部署复现证据。
- 未重新渲染120场景，官方结果复算和原函数合成测试不等于独立模型生成。

## 关联页面

- [MAGE](./paper-mage.md)
- [Agentic Real2Sim](./paper-agentic-real2sim.md)
- [3DCodeVerse](./paper-3dcodeverse.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [具身智能体基准评测](../methods/embodied-agent-benchmarking.md)
- 分开解读几何重建评分、仿真动作回放和真机任务成绩。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [论文原文与A–G](../../sources/papers/spatial_coding_first_exam_arxiv_2612_39846.md)
- [开源评测代码与CPU复算](../../sources/repos/spatial-coding-first-exam.md)
- [项目与互动榜单](../../sources/sites/spatial-coding-first-exam.md)

## 推荐继续阅读

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：绝对尺度、可见表面的证据界限。
- [仿真场景生成](../methods/robot-simulation-scene-generation.md)：从视觉重建到可执行物理场景的验收。
