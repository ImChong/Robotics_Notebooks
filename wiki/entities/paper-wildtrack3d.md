---
type: entity
project_id: wildtrack3d
arxiv: "2612.12963"
project: https://weikaih04.github.io/wildtrack3d/
code: https://github.com/weikaih04/wildtrack3d
tags: [paper, 3d-vision, object-tracking, metric-depth, manipulation]
status: complete
updated: 2026-12-28
summary: "用独立二维身份记忆与三维几何记忆，从视频逐帧估计有提示物体的米制位置、尺寸和旋转。"
original: ../../sources/papers/wildtrack3d-arxiv-2612-12963.md
sources:
  - ../../sources/papers/wildtrack3d-arxiv-2612-12963.md
  - ../../sources/sites/wildtrack3d.md
  - ../../sources/repos/wildtrack3d.md
  - ../../sources/models/wildtrack3d.md
  - ../../sources/datasets/wildtrack3d-2m.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/object-6d-pose-estimation.md
  - ./paper-grounded-action-model-3d-grounding.md
  - ./paper-foundationpose.md
---

# WildTrack3D：野外视频的米制三维目标跟踪

[论文](https://arxiv.org/abs/2612.12963v1) · [PDF](https://arxiv.org/pdf/2612.12963v1) · [项目页](https://weikaih04.github.io/wildtrack3d/) · [代码](https://github.com/weikaih04/wildtrack3d) · [权重](https://huggingface.co/weikaih/WildTrack3D) · [数据](https://huggingface.co/datasets/weikaih/WildTrack3D-2M)

## 一句话定义

首次二维框提示后，WildTrack3D 在当前和历史视频帧上关联物体身份，并利用深度锚定和物体级记忆持续估计米制三维有向包围盒。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| AUC | Area Under the Curve | 本文对一组3D IoU阈值的成功召回平均 |
| IoU | Intersection over Union | 三维包围盒体积交并比 |
| RGB-D | RGB + Depth | 彩色图及可选传感器深度 |
| GAM | Grounded Action Model | 以物体空间观测为条件的动作模型 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |

## 核心信息

- 作者：Weikai Huang、Jieyu Zhang、Sijun Li、Bowen Wen、Baicheng Wu、Gehao Zhang、Bharath Hariharan、Zhongzheng Ren、Ranjay Krishna。华盛顿大学、NVIDIA、康奈尔大学、UNC-Chapel Hill、Allen Institute for AI。
- 2026-12-08 arXiv v1 预印本，41页含附录A–H；后续公开代码和模型已可访问，但发布模型与论文训练轮次不同。
- 输入：RGB视频、首个可见帧二维提示框、相机内参（未知时可用假定视场）；传感器深度可选。输出中心 [N,3] 米、尺寸 [N,3] W/H/L 米、旋转 [N,3,3]、存在分数、掩膜和估计深度。中心和旋转在各自帧相机坐标内，移动相机时不能直接把中心序列当作固定世界系轨迹。

## 为什么重要

独立处理每一帧常在遮挡、旋转、相似物体之间发生身份切换、盒尺寸漂移和姿态翻转。稳定的对象级几何对于操作策略比单帧检测值更有意义；但包围盒并非 CAD 对齐、完整表面或抓取接触点，也不能代替机器人标定和高速控制。

## 核心原理

1. SAM 3.1 multiplex 追踪器读取二维掩码/对象指针记忆，输出存在概率、掩码、对象 token；3D 不回灌该二维记忆。
2. LingBot-Depth 依据 RGB 或 RGB-D 估计深度，3D head 的 patch token 联合视觉、内参决定的视线和对数深度/latent；3D 损失不反传至深度网。输入按比例缩放并填充至1008平方，token grid 72平方。
3. 对象查询先读三维历史（2层 cross-attention），再读当前图像 token（6层），根据掩码内深度中位数估计中心。给定掩码的中位深度 z̄、预测对数残差 δ、投影中心 (u,v)，有 z=z̄ exp(δ)，c=z K⁻¹[u,v,1]ᵀ；同时预测尺寸、6D rotation representation 和质量分数。
4. 有效历史每对象读取最近8个出现帧，单条含盒、外观和4个点云 token，保存各自相机坐标，带时间间隔和2D框偏移，不依赖已知相机外参；源码外层状态另有64条默认缓存上限。
5. 训练时统一每个 clip 首帧的轴命名并保留后续一致，避免物体翻倒导致等价旋转标注突变；加入跨1/2/4帧的中心、深度和旋转相对变化损失。训练以8帧/2 FPS采样，随机去除或稀疏化深度，使同一模型支持 RGB 和带深度输入。

### 流程总览

```mermaid
flowchart LR
  V["当前 RGB 帧 / 相机内参"] --> T["SAM 3.1 身份跟踪"]
  T <--> A["2D 记忆"]
  V --> D["LingBot-Depth"]
  Z["可选实测深度"] --> D
  T --> Q["掩码 / 对象查询"]
  D --> Q
  Q --> H["3D 头"]
  M["对象级3D历史"] --> H
  D --> H
  H --> B["中心 / 尺寸 / 姿态"]
  B --> M
  B --> P["GAM动作模型（另行训练）"]
```

## 数据与训练

WildTrack3D-2M 的14来源共238,297视频、2,289,545跟踪、42,653,603帧、869小时、12.1K类别名；视频按相机视图计，13%轨迹是移动物体，开放词表同义词可分别计数。四个新增数据为 SA-V（46,724视频，用伪度量深度和跨帧对齐平滑）、DROID（16,870成功通过筛选的录制 episode、三相机换算为50,610视频，用双目深度、SAM 3D重建及FoundationPose跨视角注册）、Kubric（78,400视频，仿真渲染盒标签）、Real-to-Sim（8,356视频，Blender合成场景）。DROID标签内部一致性不能证明绝对尺度准确；HO-Cap 64序列对照人标盒后 AUC 73.4（基线42.1）。

## 评测与指标

| 输入 | 方法 | Seen 7 | Unseen 4 | All 11 |
|---|---|---:|---:|---:|
| RGB | SAM3.1 + WildDet3D逐帧 | 10.9 | 25.5 | 16.2 |
| RGB | 论文模型 | 25.4 | 31.3 | 27.5 |
| RGB | 仓库发布模型 | 28.6 | 34.3 | 30.7 |
| RGB-D | SAM3.1 + depth lifting | 26.6 | 30.5 | 28.0 |
| RGB-D | 论文模型 | 37.4 | 49.0 | 41.6 |
| RGB-D | 仓库发布模型 | 39.1 | 51.1 | 43.5 |

AUC按3D IoU阈值0.05至0.50、间隔0.05，先跨帧/轨迹后跨基准平均，缺失盒计失败，不是任务成功率；SA-V仅伪GT单列，不入均值；Objectron没有sensor depth，因此两组均使用RGB；未见特指未参与视频训练，Objectron、ARKitScenes非评测序列的训练图像曾在图像阶段出现。论文最终模型关闭3D记忆使转动速率误差12.7→25.7 deg/s，翻转率2.1%→5.9%（消融子集）；Argoverse 2远距离准确率仍低。

## 与已有方法的对照

- [FoundationPose](paper-foundationpose.md) 估计已知对象6D姿态，WildTrack3D估计一般对象的有向盒，不等同于模型坐标中完整刚体姿态。
- 同包保留 WildDet3D 单图 prompt 接口；README 已明确继续维护于 WildTrack3D 仓库。发布模型 Omni3D RGB-D AP 50.0 对42.9；RGB only 32.9低于WildDet3D的34.2，不能称全面替代。
- 论文 WildTrack3D-Policy 将 [GAM](paper-grounded-action-model-3d-grounding.md) 的逐帧 WildDet3D+CoTracker3 换成持续3D跟踪，先对仿真渲染进行感知微调再冻结后训练动作头。LIBERO-PRO 40任务均值66.3%对GAM 61.0%，RoboTwin2.0 50任务均值57.0%对55.3%，Hard 49.0%对47.6%；使用原始干净示范，不是零训练或真实机器人成功率。
- H200上600控制步的感知平均耗时255ms对670ms（2.6倍），政策204ms、仿真21ms另计，首次grounding 1462ms未计。真实低成本机械臂仅展示视频感知跟踪，非策略闭环实机评估。

## 工程实践

固定代码见 [84d1f01](https://github.com/weikaih04/wildtrack3d/tree/84d1f01d8b63d0358dbbc2f680079416decc05b6)。README Python3.11、Torch2.8/cu128、GPU；`WildTrack3D.from_checkpoint` 加载配置和权重，`track` 对每帧 encode/step，仅用单目估计深度，不接受sensor depth；RGB-D 视频用评测路径 `scripts/unified/eval_s2_ckpt.py`，单图detect接口可接深度。默认2 FPS采样，不适合作为实时关节控制。注意输出 dims 是 W,H,L，但内部 Vis4D 10维盒顺序是 [cx,cy,cz,W,L,H,qw,qx,qy,qz]（README 单图 boxes3d 文档写成 W,H,L 与实际源码不同）。旋转矩阵从物体系到相机系；世界轨迹需独立相机位姿变换。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant U as 用户 RGB 视频和首帧框
  participant T as tracker.WildTrack3D.track
  participant S as UnifiedStream
  participant G as 3D geometry head
  participant M as Memory3D
  U->>T: frames boxes K
  T->>S: new_state
  loop 每帧
    T->>S: encode image and no sensor depth
    T->>S: step with first-frame prompt only
    S->>G: 当前特征与对象掩码
    G->>M: read 有效历史
    M-->>G: 几何上下文
    G->>M: write 本帧
    S-->>T: presence masks boxes3d
    T->>T: from_vis4d / 原图掩码
  end
  T-->>U: 每帧输出
```

独立局部验证：实际加载固定代码的纯 CPU boxes.py，5 项断言（非等尺寸角点、Vis4D W/L/H轴顺序、往返转换、投影、掩码半开框）通过；174 个核心 Python 文件 AST 解析通过。未下载权重或运行GPU模型/真机。

## 局限与风险

长时间遮挡、相似物体身份错配、远场单目深度和假定内参均可产生错误；单帧相机坐标不等于机器人基座坐标。论文代码、模型使用SAM License而非MIT/Apache；数据各源许可不同、部分外部下载和Waymo登记。发布权重额外训练8轮及16帧长上下文1轮，不能混用论文4轮数字。权重和数据仅验证元数据/文档可访问，未下载完整文件。

## 结论

分离身份与度量几何的时序记忆，能让对象级观测比逐帧检测更稳定。工程需分开验证坐标/尺度、遮挡恢复、输出新鲜度与控制闭环。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md)
- [物体6D姿态估计](../methods/object-6d-pose-estimation.md)
- [FoundationPose](paper-foundationpose.md)
- [Grounded Action Model](paper-grounded-action-model-3d-grounding.md)

## 参考来源

- [论文归档](../../sources/papers/wildtrack3d-arxiv-2612-12963.md)
- [项目页归档](../../sources/sites/wildtrack3d.md)
- [源码归档](../../sources/repos/wildtrack3d.md)
- [权重归档](../../sources/models/wildtrack3d.md)
- [数据归档](../../sources/datasets/wildtrack3d-2m.md)

## 推荐继续阅读

- [原论文 v1](https://arxiv.org/pdf/2612.12963v1)
- [项目源码](https://github.com/weikaih04/wildtrack3d)
