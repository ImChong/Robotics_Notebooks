---
type: entity
project_id: pointmapvla
arxiv: "2612.43639"
project: https://godnpeter.github.io/PointmapVLA-projectpage/
code: https://github.com/DAVIAN-Robotics/PointmapVLA
weights: https://huggingface.co/DAVIAN-Robotics/PointmapVLA-Pretrained
tags: [paper, vla, 3d-perception, pointmap, manipulation, kaist]
status: complete
updated: 2026-12-31
summary: "PointmapVLA 用机器人基座坐标系像素对齐点图与 RGB、三维 VQA 和动作联合预训练，支持视觉和几何融合；LIBERO-Plus 92.4%，RoboCasa 78.2%。"
original: ../../sources/papers/pointmapvla_arxiv_2612_43639.md
sources:
  - ../../sources/papers/pointmapvla_arxiv_2612_43639.md
  - ../../sources/sites/pointmapvla.md
  - ../../sources/repos/pointmapvla.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-seer-vla.md
---

# PointmapVLA：机器人基座坐标系点图联合预训练

## 一句话定义

每像素对齐一个机器人基座系 XYZ，把度量几何作为明确输入，与 RGB 语义及 3D VQA/动作监督共同训练，降低接触操作对隐式几何猜测的依赖。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| VQA | Visual Question Answering | 视觉问答监督 |
| DiT | Diffusion Transformer | 连续动作专家 |
| RGB-D | RGB and Depth | RGB 图像与深度 |
| OOD | Out-of-Distribution | 分布外条件 |
| FAST | Frequency-space Action Sequence Tokenization | 离散动作表示 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | [arXiv:2612.43639v1](https://arxiv.org/abs/2612.43639v1)，12-27 提交；作者标注 ICLR 2027 |
| 机构 | 韩国科学技术院（KAIST AI）、Holiday Robotics |
| 作者 | Dongyoon Hwang、Dongjin Kim、Byungkun Lee、Kyungmin Lee、Dohyun Lee、Hojoon Lee、Minho Park、Jaegul Choo |
| 代码与权重 | MIT 开源模拟 benchmark 微调与评测，HF 公开基础/微调/Longer/Stage1 权重与部分数据 |
| 规模 | Qwen3.5-4B 底座 + 点图编码器 + 32层 DiT，总参数约5.44B |

## 为什么重要

摄像头视角随机器人运动而变，RGB 不能直接提供真实位置及距离。像素对齐点图不仅告诉网络「是什么」，还统一表示「相对机器人基座在哪里」。SeeR-VLA 主要在微调引入末端相对点图，本文进一步将统一基座系几何引入大规模预训练和问答监督。两方法坐标表示不能默认互换。

## 核心机制

1. **几何构造：** 对每视角深度 D、内参 K、相机到基座变换 (R,t)，每像素点图 P=R·D·K^-1[u,v,1]+t，单位米；多视角共享基座系。一般场景采用随机 pseudo-base，坐标/向量答案同步变换。虚拟几何依赖同一像素索引，深度缺失显式 mask。
2. **双视觉编码器：** Qwen3.5-4B RGB塔复制初始化 XYZ 塔，原始 XYZ 不额外中心化；相同 patch 对齐逐元素求和（不是增加一倍视觉 token）。32层 DiT width1024、16 heads，VLM 每层 hidden 由线性投影条件进对应 DiT，独立 state token。
3. **联合预训练：** Stage1 50K steps，112 robot/256 VQA，逐 token 交叉熵监督 FAST 离散动作和文本；Stage2 50K steps，256 robot/112 VQA，引入连续 flow matching，同时保留原损失。预训练 state/action 17D；状态绝对，action chunk 首状态的相对平移/旋转/joint，夹爪绝对；避免 action expert 看到 teacher-forced target。固定完整模型微调可改 state/action 维数。
4. **数据：** 33.7K DROID（8.84M frames）与176.6K InternData-M1（67.49M frames），210.3K示范/76.33M库存帧；10.67M pointmap QA +4.09M RGB-only，实际100K更新采18.4M robot及18.4M QA draw。InternData-M1 重渲染 depth；DROID 使用 PointWorld 深度及修正外参，腕相机对齐误差超过20mm掩码。RGB/点图与相机顺序保持一致，训练中有10%全点图删除和10%单视角RGB删除。
5. **推理：** 4 Euler flow steps；LIBERO chunk8、RoboCasa/真机 chunk16，整段执行再重规划。模拟用 ground-truth depth/extrinsics，真实使用 Fast-FoundationStereo stereo depth 和标定外参；论文所称约15Hz 指 RTX4090 三视角 depth 模块，不是整机策略或电机频率。

```mermaid
flowchart TD
  R["每相机 RGB"] --> E["预训练 RGB 编码器"]
  D["深度、内参与外参"] --> P["基座系像素对齐 XYZ"]
  P --> Q["点图编码器"]
  E --> F["逐 patch 加法"]
  Q --> F
  L["任务语言"] --> V["Qwen3.5-4B"]
  F --> V
  V --> X["VQA 文本与 FAST 离散动作"]
  V --> A["逐层条件 DiT"]
  S["机器人 state"] --> A
  A --> Y["4步 Euler 流匹配、连续动作块"]
  Y --> Z["执行整段，再采样"]
```

## 源码运行时序图

固定源码以 LIBERO 评测驱动为例（共享点图数学训练/评测两种导入方式，不是虚构真机代码）。

```mermaid
sequenceDiagram
  participant D as run_eval_libero.sh
  participant E as eval_libero_vec.py
  participant P as libero_pointmap.py
  participant W as PolicyServerWrapper
  participant M as PointmapVLA
  participant H as PointmapVLAActionHead
  D->>W: server_policy.py 加载 checkpoint
  D->>E: 启动模拟客户端
  E->>W: WebSocket 握手校验状态与坐标系
  E->>P: derive_from_obs 深度与相机标定
  P-->>E: XYZ 和 valid mask
  E->>W: ModelClient.chunk_batch
  W->>M: predict_action 归一化输入
  M->>H: VLM hidden 和 state anchor
  H-->>M: 连续归一化动作块
  M-->>W: normalized_actions
  W-->>E: 反归一化、旋转转轴角
  E->>E: 执行完整 action chunk
```

## 实验与评测

| 设置 | 100K主模型 | 200K Longer |
|---|---:|---:|
| LIBERO（40×50） | 99.0% | 99.2% |
| LIBERO-Plus（10,030×1，不再微调） | 92.4% | 91.0% |
| RoboCasa（24×50，300 demo/task） | 78.2% | 79.4% |
| Franka 真机 seen/unseen | 77/48% | 80/55% |

模拟每项三次评估运行；Longer 将 Stage2 延至150K steps，Plus 下降1.4百分点。真实每任务60示范、3任务180；每模型20 trial/task/condition、共120。主模型 seen/unseen：插销75/45%、堆叠75/50%、空间指令放置80/50%，对比 Pose-VLA 总均52/27%。校准扰动1°/1cm为75/47%，3°/3cm为68/38%，7°/7cm仅28/17%；删除点图22/12%，跨视角错配30/17%，原始深度70/42%，说明几何对应与标定质量尤为关键。SpatialRGPT-Bench 70.43%（几何专项更大数据 HiSpatial 为79.28，不直接可比）。

## 与其他工作对比

- 论文的 Franka 三任务里，PointmapVLA 和 Pose-VLA 的已见及未见条件采用同一评测划分。两组应分别比较，先用未见条件判断任务内空间泛化，再用标定扰动检查部署余量。
- 原始深度是论文内部的输入替换对照，保留了大部分点图模型的真机成绩。删除或跨视角错配点图时下降更大，选传感输入时应一并验收像素对齐和外参稳定性。

## 局限与工程实践

- 部分公开：官方 MIT 仓库提供模拟微调/评测、基础及 Longer 检查点与部分数据；未提供完整预训练代码、完整预训练语料与真机代码。HF 文件清单验证7个模型，完整权重约10.884GB（3分片），不能直接在8GB RTX3070运行。Stage1-only约9.756GB；第三方数据/资产许可各自遵守。
- 训练脚本要求 CUDA12.8、至少4 GPU；LIBERO 客户端11D state不等于预训练17D，RoboCasa的动作维数和归一化由 checkpoint 指定。使用握手检查 pointmap_frame/状态宽度、同步图像及 mask。
- 深度估计和外参需要检查，精确坐标不自动保证碰撞安全。真实指标依赖本体、标定和桌面三任务微调，不等于任意机器人部署验证。
- 核查固定提交9个关键模块 AST、纯 NumPy pointmap math 7项合成断言，未加载权重或完整仿真。

## 结论

几何表示必须从预训练到部署保持坐标和像素对齐，不能只靠在微调时增加一个传感器通道。

- 采集端存 depth、内外参、同步 RGB；加载时构建基座系 XYZ。
- 报告实际训练抽样量与库存规模，比较固定预算与输入。
- 用删点图、错配、外参扰动和真实任务单独测几何价值，而非只报视觉 ID 平均成功率。
- 复用公开模拟评测入口，但完整预训练、硬件部署和许可仍需单独解决。

## 关联页面

- [机器人仿真环境集成](../methods/robot-simulation-integration.md)
- 核对 RGB、深度、基座坐标系及策略输入之间的对齐。[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [SeeR-VLA](paper-seer-vla.md)
- [VLA 纵深路线 Stage 3](../../roadmap/depth-vla.md)

## 参考来源

- [论文全文归档](../../sources/papers/pointmapvla_arxiv_2612_43639.md)
- [项目页](../../sources/sites/pointmapvla.md)
- [固定源码与公开权重核查](../../sources/repos/pointmapvla.md)

## 推荐继续阅读

- [论文附录](https://arxiv.org/html/2612.43639v1)
- [HF 模型/数据集合](https://huggingface.co/collections/DAVIAN-Robotics/pointmapvla-6ad5c4aca150e48c97576ffd)
