---
type: entity
project_id: mira-action
arxiv: "2612.36781"
project: "https://vast-eden.ai/?p=mira-action"
code: https://github.com/ZeyuanHe/Mira-action
weights: https://huggingface.co/ZeyuanHE/Mira-Action
tags: [paper, wam, visual-action, canonical-correspondence, cross-embodiment, manipulation, hku, cuhk-sz, vast-ai, sustech]
status: complete
updated: 2026-12-23
summary: "Mira-Action 把机器人表面对应编码为像素对齐的规范坐标图 CCM，与 RGB 联合视频生成；可通过神经逆动力学模型或几何求解恢复动作，已公开 RoboTwin 微调评测入口和模型。"
original:
  - ../../sources/papers/mira_action_arxiv_2612_36781.md
sources:
  - ../../sources/papers/mira_action_arxiv_2612_36781.md
  - ../../sources/sites/mira-action-official.md
  - ../../sources/repos/mira-action.md
related:
  - ./paper-openwam.md
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
---

# Mira-Action：面向机器人世界模型的规范视觉动作图

## 一句话定义

用固定参考姿态下的表面点坐标而不是当前关节角或 RGB 外观表达动作，把动作变为和 RGB 同像素、同时间的 CCM 序列，再由视频模型联合预测并解码。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CCM | Canonical Coordinate Map | 规范坐标图 |
| NOCS | Normalized Object Coordinate Space | 归一化物体坐标空间 |
| WAM | World Action Model | 世界动作模型 |
| DiT | Diffusion Transformer | 扩散 Transformer |
| VAE | Variational Autoencoder | 变分自编码器 |
| IDM | Inverse Dynamics Model | 逆动力学模型 |
| EEF | End Effector | 末端执行器 |
| OOD | Out-of-Distribution | 分布外 |

## 为什么重要

视频模型善于建模图像变化，却需要额外学会稀疏、随本体变化的关节或末端指令对应哪些像素运动。RGB 掩码颜色受光照影响，pointmap 储存当前位置而非同一表面身份。CCM 提供稳定的对应关系，可利用现成视频先验，也能通过几何优化反解动作。

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Zeyuan He、Tianjia Liu、Yang-Tian Sun、Zehuan Huang、Rui Wang、Yan-Pei Cao、Li Jiang、Xiaojuan Qi |
| 机构 | 香港大学、香港中文大学（深圳）、三启万物（VAST）、南方科技大学 |
| 版本 | arXiv v1（2026-12-22） |
| 公开状态 | 官方 GitHub 有 RoboTwin 数据生成、微调、双解码评测；HF 有预训练与微调权重。真机代码及全部大规模预训练原始数据未核实公开 |

## 核心原理

### 规范坐标与几何解码

在本体 e 的固定参考姿态中，表面点 s 的三维坐标为 X0(s)，用包围盒中心 b 和最大边长一半 r 归一化得到 φ(s)=(X0(s)-b)/r。关节 q 变化时，通过正向运动学、相机投影和深度遮挡判断得到每像素当前可见的 s；前景掩码为 1 的像素储存 φ(s) 而非当前三维位置。这个值随相机视角和动作保持不变，但像素位置会变。跨本体表示共用格式，各自仍需几何模型；训练时将参考姿态尽量对齐 ALOHA。

- 神经路线：SigLIP 提取 CCM 视觉特征，Action DiT 结合状态预测动作段。
- 几何路线：由预测 CCM 找规范表面点对应，在已标定相机中最小化稳健重投影误差初始化关节序列；再用 FK 与 nvdiffrast 可微渲染联合匹配颜色坐标和前景掩码。求解器无需额外动作解码训练，但视频模型本身必须训练。

### 统一的三种预测任务

| 模式 | RGB 条件 | CCM 条件 | 生成目标 |
|---|---|---|---|
| 动作条件世界模型 | 初始帧 | 给定动作渲染的完整 CCM | 未来 RGB |
| 从视频恢复动作 | 完整视频 | 无 | CCM 序列 |
| 联合预测执行 | 当前 RGB | 当前 CCM | 未来 RGB 与 CCM |

Wan2.2-5B 冻结 VAE 与文本编码器，头部/双腕在相同布局中拼接；RGB 与 CCM 独立编码后沿 token 轴连接，使用模态 embedding 与共享时空位置编码。训练以 flow matching 对目标 latent 加噪，条件 latent 保持干净，损失仅覆盖有效预测目标（排除 padding）；推理从噪声逐步去噪。

## 流程总览

```mermaid
flowchart LR
  Q["关节状态与本体几何"] --> FK["FK 与标定相机渲染"]
  FK --> C["当前 CCM 或已知动作 CCM 序列"]
  I["同步 RGB 与任务文字"] --> V["冻结 VAE 与文本编码器"]
  C --> V
  V --> D["共享 Wan2.2 DiT 双模态去噪"]
  D --> R["未来 RGB"]
  D --> M["预测 CCM"]
  M --> N["SigLIP + 神经 IDM"]
  M --> S["对应点与可微渲染优化"]
  N --> A["本体动作"]
  S --> A
  A --> E["执行并重新观测"]
  E --> Q
```

## 源码运行时序图

固定官方代码 42bc4c607d89838ce6489cd17a877e92f3728099 的 RoboTwin 入口。此图仅描述实际发布实现，不把论文一般 EEF 接口当成当前发布的接口。

```mermaid
sequenceDiagram
  autonumber
  participant U as mira_action.eval
  participant W as worker / rollout.run
  participant O as Capture.run
  participant P as model.Policy.predict
  participant S as Solver or neural IDM
  participant T as RoboTwin runtime
  U->>U: protocol.cases 随机场景分配
  U->>W: 加载策略权重并启动 episode
  loop 最多 13 个循环
    W->>O: 采集三视角 RGB 与当前 CCM
    O->>T: 读取实际关节及相机和当前可见几何
    O-->>W: observation.npz 与 cameras.json
    W->>P: 当前双流和指令
    P-->>W: prediction.npz 9 帧 RGB/CCM
    alt solver
      W->>S: Solver.solve 几何拟合
      S-->>W: 9x14 绝对目标
    else neural
      P->>S: SigLIP/IDM 16 步推理
      S-->>W: idm.npy 9x14 绝对目标
    end
    W->>T: boundary_targets 插值并发送目标
    T-->>W: 实际反馈和原生成功判据
  end
  W-->>U: report.json
  U->>U: summarize 结果及错误
```

## 工程实践

- 官方发布的 ALOHA 方案输入原生 RGB、CCM 各 3×240×320×3，拼为 384×320；状态从 12 个臂关节加每侧两指几何形成 16 维，次级手指由主编码器和 mimic 关系估计。预测 9 节点含当前，未来 8 节点相隔 4/15 秒，覆盖约 2.133 秒**仿真参考时间**；视频去噪 10 步，IDM 去噪 16 步。推理时延与仿真执行时间分别记录，不能据此推断实时闭环频率。
- 论文 §3.1 以每臂 EEF 平移/旋转偏量加夹爪描述动作。**发布代码** `solver/contract.py`、`robotwin/neural.py` 则执行双臂绝对 14 维关节目标：0–5 左臂 rad、6 左夹爪归一化指令，7–12 右臂 rad、13 右夹爪归一化指令。二者不要混用；神经 IDM 夹爪输出是驱动目标而不是受物体阻挡的实测开度。
- 规范图工程编码是分臂、分轴映射；左臂 X→[0.12,0.54]、右臂 X→[0.58,1]，另两轴映射 [0,1]。当前模拟器 CCM 用真实场景几何做遮挡，未来求解只用机器人几何与预测图。真机需要独立验证遮挡、标定与观测生成方案。
- `PYTHONPATH=src python -m mira_action.eval --list --limit 2` 本次 CPU 实测列出两个固定场景；不加载权重。完整闭环需要 CUDA、RoboTwin、权重；权重仓合计约 54.8 GB 存储，不等于单模型显存。原始 MIT 代码内 nvdiffrast patch 使用 NVIDIA 非商业研究限制，不能视为全部可商用。

## 实验与评测

RoboTwin2.0 评测覆盖八个任务，每任务使用 100 个随机场景。

## 反解方式与世界动作模型对比

| 对比条件 | 结果 | 证据边界 |
|---|---|---|
| 表1 VAE 重建 GT 表示 | CCM solver MAE 0.00367 vs pointmap solver 0.01055；回放 93.1% vs 90.8% | 排除视频生成误差 |
| 表2 动作条件视频 | SSIM 0.8143、PSNR 27.4462 dB；MVA LPIPS 0.1094 优于 CCM 0.1153 | 视频保真不等于动作成功 |
| 表3 从 RGB 恢复 | CCM inverse 88.5%，直接 RGB 78.5%，原专家回放 93.0% | 完整回放，不是闭环策略 |
| 表4 机器人预训练初始化，50 clean/任务训练，5 epochs | neural 48.1%、solver 35.5%、OpenWAM 45.1%、4D-WAM 45.6% | 800 随机测试，不是全基准 |
| 表4 额外 RGB-CCM 预训练 | solver 64.75%，neural 60.75% | 79,400 回合、526.77 h、32 张 A800 一轮后再微调 |
| 表5 四本体训练→留出第五 | ALOHA 29.7% vs 11.3%；Piper 13.0% vs 2.7% | 每任务×本体 100 随机场景，依赖目标标定模型 |
| 图5 Unitree G1-D | 干扰水果苹果抓放 8/10 vs Fast-WAM 4/10；新位置杯子 7/10 vs 2/10 | 每任务 50 真机示范/方法，非零样本 sim2real |

表6 精细优化远胜仅粗初始化：完整 35.5%、前帧初始化加精细优化 33.9%、仅粗初始化 3.3%；单 CCM 43.1%→联合 RGB/CCM 48.1%。失败 solver 的前景 IoU 0.7629 对比成功 0.8634，显示预测质量限制反解性能。

## 结论

Mira-Action 的重点是几何对应使视觉动作可反解，而不是取消所有学习或把每种机器人变成同一套关节索引。

- 根据动作恢复或闭环控制目标选择不同条件/预测流。
- 固定机器人几何、规范姿态、相机坐标、掩码和归一化再比较 decoder。
- 先复跑公开 800 场景中的一两个小任务，再逐步增加场景；同时报告 requested、completed、errors 与 successes。
- 真机、跨本体和大规模预训练需单独核验；保留论文与发布代码接口的差异。

## 局限与风险

跨本体尚非任意机器人的无标定迁移。视觉预测、几何优化、动作插值和执行时钟都可能是瓶颈；论文没有提供可直接作为实时控制能力的端到端硬件频率。当前仓库明确针对 RoboTwin ALOHA，神经解码器训练、G1-D 硬件脚本、全量 526.77 小时 RGB-CCM 预训练轨迹的独立下载未核实公开。CPU 只运行列表入口，GPU 推理、训练及真机指标未独立复现。

## 关联页面

- [OpenWAM](./paper-openwam.md) — 预训练来源与基线
- [世界动作模型](../concepts/world-action-models.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [动作分块](../methods/action-chunking.md)
- [机器人操作](../tasks/manipulation.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [原文 v1 通读与表格归档](../../sources/papers/mira_action_arxiv_2612_36781.md)
- [官方动态项目页核对](../../sources/sites/mira-action-official.md)
- [源码、数据协议及模型卡](../../sources/repos/mira-action.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.36781v1)
- [官方代码固定版本](https://github.com/ZeyuanHe/Mira-action/tree/42bc4c607d89838ce6489cd17a877e92f3728099)
- [RoboTwin 数据协议](https://github.com/ZeyuanHe/Mira-action/blob/main/docs/data.md)
