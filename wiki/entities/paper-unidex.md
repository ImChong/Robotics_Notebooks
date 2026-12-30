---
type: entity
project_id: unidex
arxiv: "2603.22264"
project: https://unidex-ai.github.io/
code: https://github.com/unidex-ai/UniDex
weights: https://huggingface.co/UniDex-ai/UniDex
venue: "CVPR 2026"
tags:
  - paper
  - dexterous-manipulation
  - vla
  - egocentric
  - cross-embodiment
  - motion-retargeting
  - tsinghua
  - shanghai-pil
  - sysu
  - unc-chapel-hill
topic:
  - vla
  - manipulation
status: complete
updated: 2026-12-30
original:
  - ../../sources/papers/unidex_arxiv_2603_22264.md
sources:
  - ../../sources/papers/unidex_arxiv_2603_22264.md
  - ../../sources/sites/unidex.md
  - ../../sources/repos/unidex.md
  - ../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md
related:
  - ./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md
  - ./paper-xl-vla.md
  - ./paper-do-as-i-do.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
summary: "UniDex（CVPR 2026，arXiv:2603.22264，清华/上海期智等）：构建覆盖 8 只灵巧手（6–24 主动 DoF）、52K 轨迹 / 9M 帧的第一视角 3D 数据集 UniDex-Dataset，提出 82 维功能–执行器对齐动作空间 FAAS 与基于 Uni3D + PaliGemma 流匹配的 UniDex-VLA，并设计便携采集装置 UniDex-Cap；5 项真机工具任务平均任务进度 81.0%（π₀ 38.0%），且支持 Inspire→Wuji/Oymotion 零样本迁移；HF 权重与预处理/重定向工具链已公开，但训练脚本首行注明开发中。"
---

# UniDex：面向通用灵巧手控制的第一视角机器人基础套件

**UniDex**（*UniDex: A Robot Foundation Suite for Universal Dexterous Hand Control from Egocentric Human Videos*，[arXiv:2603.22264](https://arxiv.org/abs/2603.22264)，CVPR 2026）由 **清华大学（Tsinghua University）**、**上海期智研究院（Shanghai Qizhi Institute）**、**中山大学（Sun Yat-sen University）** 与 **北卡罗来纳大学教堂山分校（UNC-Chapel Hill）** 联合提出，将大规模第一视角人类 RGB-D 视频转化为以机器人为中心的多手 3D 操作套件（数据集、统一动作空间与 3D VLA、便携采集设备）。

## 一句话定义

**一套围绕 82 维功能–执行器对齐空间（FAAS）构建的通用灵巧手基础套件：把 4 个第一视角人手数据集重定向为 8 只灵巧手共 52K 条机器人中心 3D 轨迹，训练 Uni3D + 流匹配 VLA 策略并配便携人机共训采集装置 UniDex-Cap。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FAAS | Function-Actuator-Aligned Space | 82 维统一动作空间：按执行器功能槽位对齐不同构型灵巧手（含 mimic 关节） |
| VLA | Vision-Language-Action | 接收三维视觉、语言指令与本体状态并输出动作块的策略模型 |
| IK | Inverse Kinematics | 本文在 PyBullet 中基于多指尖目标与 dummy base 的逆运动学求解 |
| DoF | Degrees of Freedom | 灵巧手自由度；UniDex-Dataset 覆盖 6–24 主动 DoF |
| RGB-D | Color and Depth Image | 彩色与深度图像；用于构建单视角场景点云并遮罩替换人手 |

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 清华大学（Tsinghua）、上海期智研究院（Shanghai PIL）、中山大学（SYSU）、北卡罗来纳大学教堂山分校（UNC-Chapel Hill） |
| **发表** | CVPR 2026（arXiv:2603.22264v1，2026-03-23） |
| **数据集** | UniDex-Dataset：52K 轨迹 / 9M 帧（30 fps），8 只手（Inspire、Leap、Shadow、Allegro、Ability、Oymotion、Xhand、Wuji，6–24 主动 DoF） |
| **真机平台** | 7-DoF Franka + RealSense L515；Inspire（6/12 DoF）、Wuji（20 主动 DoF）、Oymotion（6/11 DoF） |
| **开源状态** | **部分开源**：代码与预训练权重/标注公开（HF `UniDex-ai/UniDex`）；全量点云数据集需自行预处理（最高约 80 TB）；`train.py`/`finetune.py` 首行标注开发中；GitHub 未检出独立 `LICENSE` 文件 |

## 为什么重要

- **正面解决灵巧手“换手即重采”难题：** 对比把人手参数作为预训练目标（如 EgoVLA）后再做易错 IK 的方案，UniDex 在数据层直接把人手视频转换为**以机器人为中心的 3D 轨迹**，同时用 FAAS 对齐异构驱动器功能槽位。
- **跨手零样本迁移可验证：** 仅在 Inspire 手上微调的 *Make Coffee* 策略，无需额外微调即可零样本部署到 20 自由度的 Wuji（40%）与不同运动学的 Oymotion（60%）。
- **量化人–机共训折算率：** 借助 UniDex-Cap 便携设备在 *Make Coffee* 上测得人–机示范置换斜率约 **2:1**（人类示范采集快约 **5.2×**），同时证实**纯人类数据（r=0）无法替代真机微调**。

## 流程总览

```mermaid
flowchart LR
  Raw["第一视角 RGB-D 数据\nH2O / HOI4D / HOT3D / TACO"] --> Seg["WiLoR + SAM2 人手遮罩\n移除场景人手点云"]
  Raw --> Ret["两阶段人机协同重定向\nPyBullet 多指尖 IK + GUI dummy base"]
  Ret --> Mimic["mimic 关节迭代修正\n并覆盖 8 只灵巧手"]
  Mimic --> Align["嵌入机器人手网格点云\n针孔重投影单视角对齐"]
  Seg --> Align
  Align --> DS["UniDex-Dataset\n52K 轨迹 / 9M 帧 / FAAS 82D"]
  DS --> Pre["UniDex-VLA 预训练\nUni3D + PaliGemma + 条件流匹配"]
  Cap["UniDex-Cap\nVision Pro + L515 刚性标定"] --> Co["人机共训微调\n50 条真机示范 + 转换人手数据"]
  Pre --> Co
  Co --> Exec["Franka + Inspire/Wuji/Oymotion\n工具操作与零样本跨手迁移"]
```

## 核心原理（方法栈）

### 1）Human-to-Robot 转换管线（§3.2）

- **运动学重定向：** 对齐人手与机器人指尖目标，并在真实机器人基座前插入 6-DoF **dummy base**（`T_offset`）。先用 PyBullet 多末端 IK 自动求解，再由人在 Web GUI 拖动滑块微调 `T_offset`（每套数据集×手型做基础标定，重点修接触丰富帧），并对 Inspire/Oymotion 等 mimic 关节执行迭代修正 `q_js = k q_jm + c`。
- **视觉对齐：** 用 WiLoR 与 SAM2 遮罩去除点云中的人手，将重定向后的机器人手网格融入场景点云，再以针孔相机模型重投影回单视角 RGB-D 帧，避免深度排序错乱。

### 2）FAAS 82 维统一动作空间（§4.1 & Appendix C）

- 前 18 维编码双腕 pose（每手 6D 连续旋转 + 3D 平移；状态 `q_t` 用绝对位姿，输出动作 chunk 相对首帧）；
- 后 64 维编码双手关节（每手 32 槽：0–4 拇指、5–9 食指、10–14 中指、15–19 无名指、20–24 小指，其中 21 个基础槽跨手共享功能；25–26 为 Shadow 额外腕关节；27–31 预留未来新灵巧手）。

### 3）UniDex-VLA 架构与训练（§4.2 & Appendix A）

沿用 π₀ 骨干，将 PaliGemma 的 2D SigLIP 替换为 **Uni3D** 3D 点云编码器（输出 `H`-step FAAS 动作块），以条件流匹配目标训练，推理期使用前向 Euler 积分（`δ=0.1`）。预训练在 8×H800（BS=128，3 epochs ≈ 30k steps，约 24 h）完成；后训练在 2×H800（BS=8，50 epochs ≈ 4 h）完成。

## 实验与评测

### 五项真机工具任务（§5.2，每任务 50 条遥操示范 / 20 次试验）

| 模型 | 平均任务进度 | 最终成功率 |
|---|---:|---:|
| DP | 29.0 ± 19.9% | 22.0 ± 22.5% |
| DP3 | 35.0 ± 17.1% | 30.0 ± 18.7% |
| π₀（FAAS） | 38.0 ± 7.4% | 35.0 ± 10.0% |
| UniDex-VLA（No Pretrain） | 32.5 ± 18.5% | 23.0 ± 12.0% |
| **UniDex-VLA** | **81.0 ± 12.1%** | **76.0 ± 17.8%** |

- **泛化表现：** 空间 OOD（结合 DemoGen 点云几何编辑）与未见物体（紫色小壶）均明显领先基线；最难的剪袋子任务相对最佳竞品提升 **84.6%**。
- **零样本跨手迁移（Make Coffee，Inspire 训练，10 次试验）：** 部署至 **Wuji** 达 **40%**（π₀ 0%、No Pretrain 0%），部署至 **Oymotion** 达 **60%**（π₀ 10%、No Pretrain 5%）。
- **UniDex-Cap 人机共训（Make Coffee，20 次试验）：** 约 **2:1** 人–机置换斜率，人类示范采集速度快约 **5.2×**；无真机数据时成功率仍接近 0。

## 结论

**UniDex 的关键增益来自“机器人中心 3D 预训练 + 功能对齐槽位（FAAS）”的协同——无预训练的同构模型仅 32.5%，证明跨手先验才是灵巧工具操作的主杠杆。**

1. **FAAS 属显式工程契约路线** — 按指节功能手工映射 82 维槽位，免除推理期 IK 误差；新构型手仍需定义 `config.json` 与坐标系（X 进掌心、Z 沿手指）。
2. **数据重定向前移视觉对齐** — 抹除人手并贴回机器人手点云，显著减轻预训练与真机微调间的视觉域差，但依赖单视角 RGB-D 深度质量。
3. **2:1 置换率的前提是有真机种子数据** — UniDex-Cap 无法做到“零真机数据”直接部署，适合作为真机遥操的倍增器而非替代品。
4. **公众号信息核查补充** — 二手盘点仅列出 3 只真机评估手（Inspire / Wuji / Oymotion）；原论文数据集实际覆盖 8 只灵巧手，且主基准 5 任务仅在 Inspire 与 Wuji 上报告。
5. **复现前先检查代码成熟度** — 官方 `train.py` 与 `finetune.py` 首行标注开发中，建议先利用 HF 公开权重与 `HandAdapter` 重定向工具验证数据与接口。

## 与其他工作对比

| 对象 | 差异 |
|---|---|
| [XL-VLA](./paper-xl-vla.md) | 同样解决跨手动作对齐：UniDex 用手工功能槽位（FAAS）+ 3D 点云 + 人视频预训练；XL-VLA 用可微 FK 自监督学习连续潜动作空间 + 纯真机多手遥操数据集 |
| [EgoScale](./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) | EgoScale 在 20,854 h 2D 第一视角视频上预测人手动作验证规模律；UniDex 规模更小（52K 轨迹）但直接构建机器人中心 3D 点云与多手动作标签 |
| [Do as I Do](./paper-do-as-i-do.md) | Do as I Do 侧重单目 RGB 重建 + MuJoCo Warp 动力学重定向补全接触；UniDex 基于已有 RGB-D 标注集做运动学重定向并端到端训练 3D VLA |

## 源码运行时序图

以下时序图对齐官方仓库 [`unidex-ai/UniDex`](../../sources/repos/unidex.md) 实际文件入口（未在本地运行验证）：

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户 CLI
  participant Prep as scripts/process_*.py
  participant Adapt as HandAdapter/hand_processor.py
  participant Vis as HandAdapter/visualizer.py
  participant Train as train.py / finetune.py
  participant Mix as src/dataset/mixture.py
  participant Model as src/unidex/unidex.py

  User->>Prep: 解压并预处理 H2O / HOI4D / Hot3D / Taco
  User->>Vis: 启动 Web GUI 调整 dummy base 与 IK 参数
  User->>Adapt: --hand_type {8 hands} --dataset {4 sets}
  Adapt-->>User: 写出 retarget_RGBD/.../<hand>.h5
  User->>Train: python train.py 或 finetune.py (Hydra config/)
  Train->>Mix: 构建 MixtureDataset 与 custom_collate_fn
  Train->>Model: 实例化 Uni3D + PaliGemma 并加载预训练权重
  Model-->>Train: 条件流匹配损失与 Lightning 检查点
```

*注：核查日 `train.py` 与 `finetune.py` 首行均注释 `# ! In development, not ready for use.`，完整端到端训练复现前需核对配置与依赖路径。*

## 局限与风险

- **未利用大规模无动作标签视频（§6）：** 仍局限于带 RGB-D 与手姿标注的四类数据集，未接入纯 RGB 互联网长视频。
- **缺少触觉/力闭环：** 当前输入仅为单视角彩色点云与本体状态，难以应对高刚度滑移与精细插拔力控。
- **存储与许可门槛：** 完整预处理占用最高约 **80 TB**；GitHub 仓未提供独立 `LICENSE` 文件（仅 README 徽章标 MIT），商业复用前须核实。
- **训练脚本开发状态：** 官方 HF 已公开 `3-epochs.ckpt` 与 `32-epochs.ckpt`，但 `train.py`/`finetune.py` 标明开发中。

## 工程实践

| 项 | 核查结论（2026-12-30） |
|---|---|
| 官方仓库 | [unidex-ai/UniDex](https://github.com/unidex-ai/UniDex)（最近推送 2026-03-31，207 stars；无独立 `LICENSE` 文件） |
| 模型与标注 | [Hugging Face: UniDex-ai/UniDex](https://huggingface.co/UniDex-ai/UniDex)（公开，含 `3-epochs.ckpt`、`32-epochs.ckpt`、`H2o_annotation.tar.gz`、`hot3d_prompts.tar.gz`） |
| 全量数据集 | 需自行下载 H2O/HOI4D/HOT3D/TACO 并预处理；`datasets/UniDex-ai/UniDex` 返回 HTTP 401（无独立公开仓） |
| 新增手型 | 按 `HandAdapter/urdf/<Name>/config.json` 与坐标系约定（X 入掌、Z 沿指）接入 |
| 源码运行时序图 | 见上文（对齐 `scripts/`、`HandAdapter/`、`train.py`/`finetune.py`） |

## 关联页面

- [跨本体迁移纵深路线](../../roadmap/depth-cross-embodiment.md) — Stage 1 统一接口（FAAS 槽位对齐）
- [VLA 纵深路线](../../roadmap/depth-vla.md) — Stage 3 数据与 Scaling
- [XL-VLA（跨手潜动作表示）](./paper-xl-vla.md) — 自监督潜空间对齐对照
- [EgoScale](./paper-sa-2602-16710-egoscale-scaling-dexterous-manipulation-with-div.md) — 第一视角人类数据规模律
- [Do as I Do](./paper-do-as-i-do.md) — 野外单目重建与动力学重定向
- [VLA 方法页](../methods/vla.md)
- [Manipulation（操作任务）](../tasks/manipulation.md)

## 参考来源

- [unidex_arxiv_2603_22264.md](../../sources/papers/unidex_arxiv_2603_22264.md) — 论文 v1 HTML 全文摘录
- [unidex.md](../../sources/sites/unidex.md) — 官方项目页核查
- [unidex.md（repo）](../../sources/repos/unidex.md) — 官方 GitHub 仓库入口与开放状态核查
- [深蓝具身智能：2027 年灵巧手要铺开，得解决两件事儿](../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md) — 二手盘点线索

## 推荐继续阅读

- [UniDex arXiv HTML 全文](https://arxiv.org/html/2603.22264)
- [UniDex 官方项目页](https://unidex-ai.github.io/)
- [UniDex Hugging Face 权重与标注](https://huggingface.co/UniDex-ai/UniDex)
