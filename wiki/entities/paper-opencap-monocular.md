---
type: entity
tags: [paper, motion-capture, monocular-video, biomechanics, opensim, clinical, human-motion, wham, university-of-utah, upstream]
status: complete
updated: 2026-12-11
arxiv: "2603.24733"
venue: "2026 · arXiv preprint"
code: https://github.com/utahmobl/opencap-monocular
related:
  - ../concepts/motion-retargeting-pipeline.md
  - ../concepts/motion-retargeting.md
  - ./gvhmr.md
  - ./freemocap.md
  - ./paper-mamma-markerless-motion-capture.md
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../methods/motion-retargeting-gmr.md
sources:
  - ../../sources/papers/opencap_monocular_arxiv_2603_24733.md
  - ../../sources/sites/opencap-monocular-github-io.md
  - ../../sources/repos/opencap-monocular.md
original:
  - ../../sources/papers/opencap_monocular_arxiv_2603_24733.md
summary: "OpenCap Monocular（arXiv:2603.24733）：单台静态智能手机视频经 WHAM 初始化、物理约束优化与 OpenSim IK，输出临床级 3D 运动学与肌肉骨骼动力学（关节力矩、GRF）；相对纯 CV 回归显著降误差，行走 GRF 可达双相机 OpenCap 水准。"
---

# OpenCap Monocular：单手机视频的人体运动学与动力学

**OpenCap Monocular**（*3D Human Kinematics and Musculoskeletal Dynamics from a Single Smartphone Video*，犹他大学运动生物工程实验室 MoBL，[arXiv:2603.24733](https://arxiv.org/abs/2603.24733)；[项目页](https://utahmobl.github.io/OpenCap-monocular-project-page/)，[代码](https://github.com/utahmobl/opencap-monocular)，[opencap.ai](https://opencap.ai)）面向 **康复、运动科学与大样本临床筛查**，在计算机视觉姿态估计之后插入物理约束优化与 OpenSim 肌肉骨骼仿真。

## 一句话定义

**从单台静态智能手机视频出发，先用 WHAM + ViTPose 做单目 3D 姿态初值，再经两阶段全序列物理约束优化消除脚滑与平移漂移，映射至 33-DoF OpenSim 肌肉骨骼模型，输出临床级 3D 骨骼运动学与动力学（关节力矩、GRF、肌力）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MoCap | Motion Capture | 动作捕捉；本文对标实验室 marker-based 金标准 |
| IK | Inverse Kinematics | 由虚拟/皮肤 marker 反解关节角；OpenSim 管线核心步骤 |
| GRF | Ground Reaction Force | 地面反力；行走动力学与关节负荷关键观测量 |
| WHAM | World-grounded Human Activity and Motion | 单目 3D 人体姿态与接触概率初始化骨干（本管线 Stage 0） |
| SMPL | Skinned Multi-Person Linear Model | 参数化人体网格；物理优化与 38 个虚拟 marker 提取的中间表示 |
| OpenSim | — | 开源肌肉骨骼仿真平台；输出 `.trc`/`.mot` 与缩放模型 |
| MAE | Mean Absolute Error | 平均绝对误差；论文报告 18 旋转 DoF 4.8°、骨盆平移 3.4 cm |
| KAM | Knee Adduction Moment | 膝内收力矩；行走中内侧膝骨关节炎（OA）进展关键负荷指标 |
| STS | Sit-to-Stand | 坐站过渡；用于评估衰弱前期股四头肌代偿策略的临床任务 |

## 为什么重要

- **把生物力学评估装进口袋：** 相对实验室 Vicon + 测力台（>15 万美元、数小时/人），单手机 + 云端 **<2 分钟** 出运动学，使诊所/居家大规模队列研究可行。
- **不止运动学：** 相对 [GVHMR](./gvhmr.md) 等 **SMPL 世界轨迹** 上游，OpenCap Monocular 明确追求 **动力学可解释量**（膝伸展力矩、膝内收力矩、股四头肌力等），并已用临床意义阈值验证（衰弱 ~11 Nm、膝 OA ~0.5% BW·ht）。
- **物理精炼优于纯回归：** 论文报告相对「CV + OpenSim IK」基线，旋转精度 **+48%**、平移 **+69%**；说明 **优化层** 对脚滑、穿地、漂移的修正对生物力学可信度至关重要。
- **OpenCap 生态单相机延伸：** 在已服务 1.4 万研究者、40 万试次的双相机 [OpenCap](https://opencap.ai) 之上，把硬件门槛再降到 **一台 iPhone/iPad**，仍保持与金标准可比精度。

## 流程总览

```mermaid
flowchart TB
  subgraph in [采集]
    phone["静态 iPhone/iPad<br/>前方 45° · 全身入画"]
    cloud["opencap.ai<br/>HIPAA 云端上传"]
    phone --> cloud
  end
  subgraph cv [计算机视觉]
    vit["ViTPose<br/>2D 关键点 + 置信度"]
    wham["WHAM<br/>SMPL 全局姿态初始化"]
    cloud --> vit --> wham
  end
  subgraph opt [物理精炼优化]
    s1["Stage 1: β + 相机外参<br/>重投影 + 身高先验"]
    s2["Stage 2: 姿态/平移/朝向<br/>脚滑·穿地·速度惩罚"]
    wham --> s1 --> s2
  end
  subgraph bio [生物力学]
    vm["虚拟皮肤 marker<br/>SMPL 顶点提取"]
    osim["OpenSim IK<br/>关节角 · TRC/MOT"]
    dyn["动力学估计<br/>仿真 + ML（GRF 等）"]
    s2 --> vm --> osim --> dyn
  end
  subgraph out [产物]
    json["mono.json → Visualizer"]
    files["*.trc · *.mot · *_scaled.osim"]
    dyn --> json
    osim --> files
  end
```

## 核心原理

### 1）WHAM 初始化与已知局限

- **WHAM** 提供全局 SMPL 序列（体型 $\beta_0$、姿态 $\theta_0$、根平移 $\tau_0$、全局朝向 $\Gamma_0$）、相机外参初值 $\xi$，以及脚跟/脚趾的 **地面接触概率**。
- **ViTPose** 提供 2D 关键点坐标 $\mathbf{x}_i^{2D}$ 与置信度权重 $w_i$，供 WHAM 内部与后续优化共同使用。
- 纯回归输出存在 **平移漂移、脚滑与穿地**（5 次坐站后 CV+IK 骨盆平均漂移达 56.9 cm），直接送入物理接触仿真无法稳定追踪——这是引入全序列物理精炼优化的直接动机。

### 2）两阶段全序列物理优化（PyTorch + GPU）

假设相机 **静止**、被试身高 $\hat{h}$ 已知（采集时录入）、体型 $\beta$ 随时间恒定，且 iOS 相机内参 $K$ 来自 2018 年后机型数据库。两阶段均对整段视频全序列同时自动微分优化：

| 阶段 | 优化变量 | 固定变量 | 目标函数组成 |
|------|----------|----------|--------------|
| Stage 1 | 体型 $\beta$、相机外参 $\xi$ | $\theta_0, \tau_0, \Gamma_0$ | $w_r L_{\mathrm{repr}} + w_h L_{\mathrm{height}} + w_\beta L_\beta^{\mathrm{reg}}$（置信度加权 2D 重投影 + 身高先验 $(\hat{h}-h)^2$ + $\beta$ 偏离 $\beta_0$ 正则） |
| Stage 2 | 姿态 $\theta$、根平移 $\tau$、朝向 $\Gamma$、外参 $\xi$ | $\beta$ | $w_r L_{\mathrm{repr}} + w_c L_{\mathrm{cam}} + w_v L_{\mathrm{foot\,vel}} + w_s L_{\mathrm{foot\,slide}} + w_f L_{\mathrm{flat}} + w_{sm} L_{\mathrm{smooth}}$（重投影 + 外参偏离 + 接触期足跟/足趾速度/滑移/地平高度一致 + 关节线性速度平滑） |

- **动作自适应权重：** 运行时调用 **Video-LLaMA3** 对视频动作自动分类（行走 / 深蹲 / 坐站 / 其他），按类别加载论文 Table S1 标定的优化权重预设（见「工程实践」）；未启用 Video-LLaMA3 时代码回退基于踝速的 `detectGait` 与通用 `Other` 权重。

### 3）虚拟 Marker、33-DoF OpenSim IK 与动力学后处理

- **38 个虚拟表面 marker：** 从默认站立姿态 SMPL 网格提取静态 marker 用于 OpenSim Scale 缩放骨骼模型；再从 Stage 2 精炼姿态 $(\theta_{\mathrm{opt2}}, \tau_{\mathrm{opt2}}, \Gamma_{\mathrm{opt2}})$ 提取动态 marker 轨迹送入 OpenSim IK，输出标准 `.trc`/`.mot` 与 `*_scaled.osim`。
- **33-DoF 肌肉骨骼模型：** 骨盆 6 DoF、腰椎 3 DoF、双髋各 3 DoF、双膝各 1 个独立屈伸 DoF（6 轴运动中 5 轴设为屈伸角的样条约束，避免 SMPL 三轴膝关节的生理失真）、双踝各 2 DoF、双肩各 3 DoF、双肘各 2 DoF，以及双足跖趾（MTP）各 1 DoF（仅在物理动力学仿真中解锁）。
- **动力学估计双路径：**
  - **肌肉/力矩驱动最优控制仿真（坐站等全活动通用）：** 每足配置 6 个平滑 Hunt-Crossley 接触球，在 CasADi 中采用直接配点法构建最优控制问题，由 IPOPT + OpenSimAD 自动微分求解，在追踪运动学的同时最小化肌激活平方和并保证零骨盆残余力/力矩（[opencap-processing](https://github.com/opencap-org/opencap-processing)）。
  - **ML + 仿真混合管线（行走）：** 先由 **GaitDynamics** 基础模型从单目运动学直接预测行走 GRF，再在物理仿真中追踪预测 GRF 以求得膝内收力矩（KAM）等关节力矩（[opencap-processing-grf](https://github.com/opencap-org/opencap-processing-grf)）。

## 源码运行时序图

入口：离线调试运行 `python run_mono_standalone.py`（调用 `initialize_wham()` 与 `run_mono_standalone()`），或以 `python mono_api.py` 启动 FastAPI 服务并向 `POST /run_mono` 提交任务。

```mermaid
sequenceDiagram
  autonumber
  participant Entry as run_mono_standalone.py / mono_api.py
  participant Prep as utilsCameraPy3 / convert_to_avi
  participant WHAM as WHAM/demo.py main_wham
  participant Optim as optimization.py run_optimization
  participant Form as optimization_formulations.py
  participant OS as utils_opensim.py SMPL_to_Opensim
  participant Viz as visualization/utils.py

  Entry->>Prep: 调用 getVideoRotation 检测视频方向，MOV 时调用 convert_to_avi 转码
  Entry->>WHAM: 调用 initialize_wham 与 main_wham 加载 WHAM 与 ViTPose 模型
  loop 逐帧 2D 关键点跟踪与特征提取
    WHAM->>WHAM: DetectionModel.track 与 tracking_filters 过滤并由 FeatureExtractor 提特征
  end
  WHAM->>WHAM: CustomDataset 封装并推理 network 与 TemporalSMPLify，保存 wham_output.pkl
  Entry->>Optim: 调用 run_optimization 载入 WHAM 结果与设备相机内参
  Optim->>Optim: detectGait 与 predict_activity_from_video 判定动作并加载参数
  Optim->>Form: 调用 OptimizeExtrinsics.optimize 求解相机外参与体型 beta
  Optim->>Form: 调用 OptimizePose.optimize 联合优化 SMPL 姿态、根平移与相机参数
  Optim->>OS: 实例化 SMPL_to_Opensim 依次执行 smpl_to_trc、scale_model 与 run_ik
  OS-->>Optim: 输出 .trc、*_scaled.osim 与 .mot 运动学文件
  Entry->>Viz: 调用 generateVisualizerJson 读取缩放模型与 .mot 生成 mono.json
```

图依据：`utahmobl/opencap-monocular@48e9456`（2026-12-07 核对），通读了 `README.md`、`installation/INSTALL_SLIM.md`、`run_mono_standalone.py`、`mono_api.py`、`WHAM/demo.py`、`optimization.py`、`utils/optimization_formulations.py` 与 `utils/opensim/utils_opensim.py`；未下载 WHAM/ViTPose/SMPL 权重或运行推理。

## 工程实践

### 1）采集规范与云端延迟（论文 §2.1、§2.3 与项目页）

- **设备与布置：** 单台 iPhone/iPad（2018 年后机型自动匹配内参数据库）固定于三脚架；被试前方 **45°**（前外侧视角），全程全身入画且距相机 **<5 m**。搭建耗时 **<1 分钟**，无需标定板或测力台。
- **环境要求：** 正常室内光、避免强阴影或逆光、前景避免多人、着贴身衣物（避免宽松/多层衣物遮挡轮廓）。
- **云端处理：** 经 HIPAA 合规平台 `https://app.opencap.ai` 上传排队，单台 **NVIDIA RTX 4090 GPU** 处理 10 s 视频耗时 **<2 分钟**；运动学结果生成 `mono.json` 在 Visualizer 在线回放，或通过 API 下载 `.trc`/`.mot`/`*_scaled.osim` 后离线跑动力学。

### 2）Stage 2 动作分类权重预设（论文 Supplementary Table S1）

| 参数 | Walking | Squats | STS | Other |
|------|---------|--------|-----|-------|
| 滤波截止频率 (Hz) | 6 | 4 | 4 | 8 |
| 重投影权重 $w_r$ | 50 | 50 | 250 | 50 |
| 接触速度权重 $w_v$ | 1 | 1 | 1 | 1 |
| 接触位置/滑移权重 $w_s$ | 100 | 100 | 100 | 100 |
| 平滑权重 $w_{sm}$ | 10 | 10 | 10 | 10 |
| 地平高度权重 $w_f$ | 100 | 10 | 50 | — |

### 3）本地复现与开源许可核查

- **安装环境（`installation/INSTALL_SLIM.md`）：** Ubuntu 20.04/22.04、Python 3.9、NVIDIA driver ≥ 520、`PyTorch 2.1.2+cu118`、`mmcv-full==1.7.2`、`opensim=4.4=py39np121`（强制钉定 `numpy==1.21.6`，不可升至 >1.23）。`INSTALL_SLIM` 已移除 DPVO（静态相机走零角速度回退）与 PyTorch3D，并提供 `docker/` 生产部署选项。
- **可选服务：** 部署 [VideoLLaMA3](https://github.com/DAMO-NLP-SG/VideoLLaMA3) 并配置 `.env` 的 `VIDEOLLAMA_URL` 启用自动动作分类；SMPL 权重须单独向 MPI 注册下载；离线动力学分析另需 [opencap-processing](https://github.com/opencap-org/opencap-processing) 与 [opencap-processing-grf](https://github.com/opencap-org/opencap-processing-grf)。
- **许可差异核对：** 论文 §9 文本写为 Apache 2.0 许可，但官方 GitHub 仓库 `utahmobl/opencap-monocular` 的实际 `LICENSE` 与 `README.md` 声明为 **PolyForm Noncommercial License 1.0.0**（仅限非商业用途），且上游 SMPL 亦受 MPI 非商业科研协议约束，商业落地须另行授权。

## 实验与评测

验证基于公开多相机 OpenCap 数据集（[simtk.org/opencap](https://simtk.org/opencap)，$n=10$ 名健康成人：5 女，26±4 岁，74±8 kg），取 **45° 前外侧机位**，每人含 10 次深蹲（含单脚减载变体）、10 次坐站（5 次自然 + 5 次增大躯干前倾）与 6 次行走（含躯干晃动代偿），以实验室 marker mocap + 测力台为金标准：

| 任务 / 指标 | 关键结果 |
|-------------|----------|
| 全任务运动学（行走/深蹲/坐站） | 18 旋转 DoF MAE **4.8°**；骨盆平移 MAE **3.4 cm**（与双相机 OpenCap 差距在 1° / 2 cm 内） |
| vs 纯回归基线（CV+IK） | 旋转误差降 **4.5°（-48%，$p=0.036$）**、平移误差降 **7.6 cm（-69%，$p<0.001$）** |
| 5 次坐站累积平移漂移 | CV+IK 骨盆平均漂移 **56.9 cm** → OpenCap Monocular 降至 **4.9 cm** |
| 行走 GRF（配合 GaitDynamics） | 垂直向 MAE **9.7% BW**（显著优于 CV+IK 的 13.6% BW，$p=0.002$；内外侧 $p=0.002$，前后向 $p=0.065$）；不逊于双相机 OpenCap（12.2–13.5% BW） |
| 坐站膝伸展力矩（病例 1） | 正确检出躯干前倾代偿导致的膝力矩下降（$p=0.015$）、髋/踝力矩上升（$p=0.003, 0.044$）；$r^2=0.64$、MAE **5.8 Nm**（低于 ~11 Nm 衰弱前期阈值） |
| 行走第一峰值 KAM（病例 2） | 混合动力学管线 MAE **0.36% BW·ht**（双相机 OpenCap 为 0.41% BW·ht），低于 ~0.5% BW·ht 膝 OA 进展临床阈值 |

## 与机器人学习栈的对比

| 维度 | OpenCap Monocular | GVHMR / GMR 主线 |
|------|-------------------|------------------|
| 主输出 | OpenSim 关节角、力矩、GRF | 世界系 SMPL → 机器人 IK 重定向 |
| 优化目标 | 生物力学可信度、临床指标 | 几何跟踪、仿真可执行参考 |
| 典型下游 | 康复评估、流行病学、运动医学 | 模仿学习、WBT、遥操作参考 |
| 可衔接点 | `.trc`/`.mot` 可作 [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) 的 **生物力学约束运动学源**；需额外坐标/骨架映射 | 人形数据管线默认上游 |

> **选型提示：** 若目标是 **人形策略训练参考轨迹**，优先 [GVHMR](./gvhmr.md) + [GMR](../methods/motion-retargeting-gmr.md)。若需要 **带动力学标注的人体运动**（力矩/GRF）或 **临床可比指标**，OpenCap Monocular 更合适。

## 结论

**OpenCap Monocular 真正卖的不是单目姿态估计，而是 WHAM 之后补上的那层物理约束优化 + OpenSim：它把一台手机推到「临床可比的动力学指标」，代价是必须接受静态机位与已验证活动类型这组强前提。**

- 起作用的是优化层而非视觉骨干：相对「CV + OpenSim IK」基线，旋转精度 +48%、平移 +69%，改善的正是纯回归残留的脚滑、穿地与平移漂移。
- 值得看的指标在动力学侧：坐站膝伸展力矩误差低于 ~11 Nm 衰弱阈值、行走膝内收力矩低于 ~0.5% BW·ht、行走 GRF 可达双相机 OpenCap 水准——这才是它区别于纯 SMPL 世界轨迹类上游的地方。
- 适用边界很硬：相机需静止、被试 <5 m 且全程全身入画、身高须录入、iOS 内参依赖机型数据库；已验证行走/深蹲/坐站，跳跃当前不可靠，宽松衣物与强阴影是已知失败诱因。
- 不要把它当人形策略的重定向上游：输出是 OpenSim 骨架的关节角与力矩，与机器人 DoF/接触模型不同，上机器人仍需 [Motion Retargeting](../concepts/motion-retargeting.md)；训练参考轨迹优先 [GVHMR](./gvhmr.md) + [GMR](../methods/motion-retargeting-gmr.md)。
- 工程可用性是它的另一半价值：云端 <2 分钟出运动学、代码开源，`.trc`/`.mot` 可作 [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) 的生物力学约束运动学源（需额外坐标/骨架映射）。

## 局限与风险

### 原文与工程适用边界（§4 与仓库核查）

1. **长腾空相动作失效：** Stage 2 与初始化高度依赖 WHAM 的脚跟/脚趾接触概率，在 **跳跃** 等长腾空相任务中接触判断不可靠，论文明确指出当前表现不佳。
2. **验证人群与视角局限：** 现有验证仅覆盖 **10 名年轻健康成人**（26±4 岁），尚待在病理步态、老年衰弱及神经肌肉疾病队列中验证；实验仅验证 **45° 前外侧单一机位**（正前/正侧单视角受遮挡与面外深度缺失影响质量明显下降）。
3. **强前提限制通用视频复用：** 管线假设 **相机完全静止、身高已知、iOS 设备内参在库**，因此无法直接不经改造用于手持跟拍视频或任意互联网视频库。
4. **商业许可限制：** 仓库实际采用 **PolyForm Noncommercial 1.0.0**，且 SMPL 模型禁止商业使用（尽管论文 §9 文本写 Apache 2.0）；商业产品化需与版权方及 MPI 另行签约。

### 常见误区

1. **= 单目 WHAM：** WHAM 只是初始化；价值在 **全序列物理优化 + OpenSim + 动力学**。
2. **= 双相机 OpenCap 完全等价：** 单相机在部分平移/遮挡场景更敏感；但论文显示行走 GRF 可 **持平或优于** 双相机系统。
3. **输出可直接驱动人形电机：** OpenSim 骨架与机器人 DoF/接触模型不同；上机器人仍需 [Motion Retargeting](../concepts/motion-retargeting.md) 与物理筛选。
4. **任意手机视频即可：** 需 **静态机位 + 验证过的活动类型**；手持跟拍、跳跃等未验证场景易失败。

## 关联页面

- **单目 HMR 对照：** [GVHMR](./gvhmr.md) — 世界系 SMPL 上游，机器人栈更常见；[MAMMA](./paper-mamma-markerless-motion-capture.md) — 多视角高精度 SMPL-X。
- **开源 MoCap 对照：** [FreeMoCap](./freemocap.md) — 教学向多相机 3D 重建，无 OpenSim 动力学。
- **重定向流水线：** [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) — TRC/MOT 可作为异构源之一，但非默认路径。
- **人体动作索引：** [Human Motion 分类](../overview/paper-notebook-category-14-human-motion.md)
- **外观生成对照：** [4DAnyone](./paper-4danyone.md) — 同是单目入口，但下游是多视角 / 4DGS 外观，不是 OpenSim 运动学。

## 参考来源

- [OpenCap Monocular 论文归档（arXiv:2603.24733）](../../sources/papers/opencap_monocular_arxiv_2603_24733.md)
- [OpenCap Monocular 项目页](../../sources/sites/opencap-monocular-github-io.md)
- [utahmobl/opencap-monocular 代码索引](../../sources/repos/opencap-monocular.md)

## 推荐继续阅读

- [OpenCap Monocular 项目页](https://utahmobl.github.io/OpenCap-monocular-project-page/) — demo 与 Vicon 对比可视化
- [opencap.ai](https://opencap.ai) — 免费采集与云端处理
- [arXiv:2603.24733](https://arxiv.org/abs/2603.24733) — 完整方法与临床验证
- [GitHub: opencap-monocular](https://github.com/utahmobl/opencap-monocular) — 本地复现与 `INSTALL_SLIM.md`
- [OpenCap Visualizer](https://visualizer.opencap.ai) — `mono.json` 交互查看
