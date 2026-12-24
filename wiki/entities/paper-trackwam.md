---
type: entity
project_id: paper-trackwam
arxiv: "2611.39292"
project: https://zeying-gong.github.io/TrackWAM-Web/
code: https://github.com/Zeying-Gong/TrackWAM
weights: https://huggingface.co/zgong313/TrackWAM-v1-baseline
status: complete
updated: 2026-12-24
tags: [paper, navigation, visual-tracking, world-action-models, hkust-gz, hkust, zju, om-ai-lab]
summary: "以目标模板、因果视觉历史和未来空间状态估计驱动具身跟随；公开 v1 四帧推理基线、权重和闭环基准，完整论文模型待发布。"
original: ../../sources/papers/trackwam_arxiv_2611_39292.md
sources:
  - ../../sources/papers/trackwam_arxiv_2611_39292.md
  - ../../sources/repos/trackwam.md
  - ../../sources/sites/trackwam.md
  - ../../sources/models/trackwam-v1-baseline.md
  - ../../sources/datasets/forktrack-bench.md
related:
  - ./paper-trackvla.md
  - ./repo-wsakobe-trackvla.md
  - ./paper-lightnav-0.md
  - ../concepts/world-action-models.md
  - ../methods/robot-navigation-workflow.md
  - ../methods/generative-world-models.md
---

# TrackWAM：具身视觉跟踪的预测动力学 / Learning Predictive Dynamics for Embodied Visual Tracking

**一手资料：** [论文 v1](https://arxiv.org/abs/2611.39292v1) · [项目主页](https://zeying-gong.github.io/TrackWAM-Web/) · [代码](https://github.com/Zeying-Gong/TrackWAM) · [v1 基线权重](https://huggingface.co/zgong313/TrackWAM-v1-baseline) · [ForkTrack-Bench](https://huggingface.co/datasets/zgong313/ForkTrack-Bench) · [TrackData](https://www.modelscope.cn/datasets/a597836509/TrackData)。2026-12-24 核查：已公开的是 Starter v1，不是论文所有结果对应的完整模型。

## 一句话定义

用固定目标外观模板从自中心图像历史识别并预测移动目标的空间状态，再生成闭环跟随的短程 SE(2) 航点轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| EVT | Embodied Visual Tracking | 具身视觉跟随 |
| WAM | World-Action Model | 将预测状态与动作生成耦合 |
| UWB | Ultra-Wideband | 可选目标测距与方位输入 |
| BFT | Branched Future Tracking | 相同历史、不同目标后续路线的配对测试 |
| SR / TR / CR | Success / Tracking / Collision Rate | 成功、持续跟随和碰撞指标 |

## 为什么重要

机器人转向会改变下一张图像，跟错人、遮挡或窄门卡住都会改变未来可见性。相较每步运行大型多模态模型，固定模板初始化后可以让目标感知和短程规划运行在较轻的策略上。该层输出底盘速度或航点，不替代四足步态控制、关节 PD 或独立避障安全层。

## 核心信息

| 项 | 内容 |
| --- | --- |
| 论文 | arXiv:2611.39292v1，2026-11-29，17 页（含附录 A–E） |
| 作者 | Zeying Gong、Heting Ying、Peng Liu、Yangyi Zhong、Rong Li、Tiancheng Zhao、Junwei Liang（后两位通讯） |
| 机构 | 香港科技大学（广州）、Om AI Research（联汇科技 OmAI 实验室）、浙江大学滨江研究院、香港科技大学 |
| 开源 | 推理基线、模型权重、两个闭环评估器、数据清单/训练归档；代码与 HF 卡标注 Apache-2.0，完整训练与论文 checkpoint 待发布 |
| 机器人 | 论文真机 Unitree Go2，Jetson AGX Thor T5000；数据支持 Go2、Dingo、G1，不等于 G1 真机验证 |

## 方法与流程总览

论文 §3–4 与附录 A：DINOv2 ViT-B/14 register 冻结编码，取 2/5/8/11 层，经 DINO-Foresight PCA 得 1152D 特征，适配至384D；32 帧因果历史、首帧目标框裁剪和执行命令历史。3 个 Track Perceiver Blocks 以64个 query 双向读写场景特征。冻结未来特征预测器读最近4帧预测下一帧 latent，World Expert 联合读出当前/未来可见性、48×48 像素分布（另有不可见类）以及本体坐标系3D目标点及不确定度。Action Expert 条件于这些空间读出、差值与隐特征，16层/1024宽/32头，4步 Euler flow matching 输出8×3归一化平面位姿增量，每步0.1秒；反归一化累加得到0.8秒轨迹，下一观测再规划。训练冻结视觉和预测骨干，第一阶段空间监督（TPT-Bench、ForkTrack、EVT），第二阶段专家动作监督及在线 DAgger；8张 H100 训练，4张 RTX4090 进行 Isaac Sim 滚动评测。

```mermaid
flowchart LR
  I["32帧RGB历史与首帧框"] --> V["冻结 DINOv2-B"]
  V --> Q["3层 Track Perceiver"]
  V --> F["最近4帧预测未来视觉 latent"]
  Q --> W["当前和未来空间读出"]
  F --> W
  H["已执行命令历史"] --> W
  W --> A["Action Expert 条件 flow matching"]
  Q --> A
  H --> A
  A --> P["8×3 位姿增量，0.8秒轨迹"]
  P --> C["底盘速度控制"]
  C --> I
```

## 源码运行时序图

2026-12-24 固定 [20ab9b18](https://github.com/Zeying-Gong/TrackWAM/tree/20ab9b18a65ee570d57d62dff277451b0b074ac1)。下图是**真实公开 v1** 的 `demo_infer.py`→`TrackWAMv1Session.step`，不是上面的论文架构。HTTP 版 `serve_policy.py` 提供同类因果缓存、动态 microbatch 和预测/解码，可跨仿真进程调用。

```mermaid
sequenceDiagram
    autonumber
    participant D as demo_infer.py
    participant S as TrackWAMv1Session
    participant E as ViT-S/14 encoder
    participant M as predict_from_features
    participant A as adapter and Action Expert
    participant C as SE2 decoder
    D->>S: step RGB timestamp first bbox optional UWB
    S->>E: 224x224 image and first crop
    E-->>S: 256x384 patch tokens
    S->>S: cache 40 and select 4 causal times
    S->>M: features template geometry times noise
    M->>A: 3-block fusion and 4 Euler steps
    A-->>M: 7x4 poses and pooled query context
    M-->>S: poses and 3-value polar geometry head
    S->>C: x y yaw target geometry
    C-->>D: trajectory and velocity command
```

## 工程实践

### 实际公开接口（v1 baseline）

| 环节 | 源码事实 |
| --- | --- |
| 观测 | `step(rgb, timestamp_s, initial_bbox, uwb, action_dt)`；RGB 图像 resize 224×224 且 ImageNet 归一化；首帧 xyxy 框固定缓存，后续不能再传。时间戳严格递增。 |
| 历史 | 40帧 feature ring buffer，因果选 t−1.5、−1.0、−0.5、t 时刻及之前最近帧，冷启动重复最早帧；视觉张量 `[B,4,256,384]`，模板 `[B,256,384]`。不是论文的32帧。 |
| UWB | 可选 `[range_m,bearing_rad]`（机器人前为+x，左为+y），编码 `[r/10,sinθ,cosθ,age/0.5,valid]`；有效读数年龄0–0.5秒，UWB模式无框时必须有可用 UWB。RGB 模式忽略 UWB。 |
| 模型 | ViT-S/14 冻结；GoalMetaQueryAdapter 3层 read-write-reread，16个条件 slot，16层 flow action expert，4步 Euler。没有论文版 DINO-Foresight 独立未来特征预测/dual spatial readout，也未传入历史执行命令张量。 |
| 输出 | 7×4 `[x,y,sin(yaw),cos(yaw)]`（0.7秒，0.1秒/航点），目标几何 `[log(range),cos(bearing),sin(bearing)]`；decode 得7×2 `xy`、7维 `yaw`、`command`（vx、vy、yawrate及估计目标距离/角度）和 `habitat_action`。 |
| 真机样式解码 | 第二航点位移及航向除0.2秒；默认 vx±1.2m/s、vy±0.5m/s、yawrate±1.5rad/s，预测距离低于1.5m降低正向速度。不是经实机安全认证的完整控制器。 |
| 仿真 | Habitat `action_dt=0.048s` / 内部0.025s单子步补偿1.92、用实际 world clock；ForkTrack Isaac Sim 4.5 按20Hz仿真观测与动作协议运行，BFT 按组分片及审计共享前缀。均不等于真实硬件端到端推理频率。 |

### 可执行入口和资产准备

- `python demo_infer.py --mode rgb --output outputs/demo_rgb.png`，仓库自带8张384×384图与时间戳/可选UWB；自有视频支持 `--video ... --bbox x1 y1 x2 y2 --sample-hz 4.0`。
- `python serve_policy.py --host 127.0.0.1 --port 8765 --mode rgb`；`GET /health`，`POST /reset`（session_id、mode），`POST /act`（JPEG/PNG base64、timestamp_s、首次bbox、optional uwb、action_dt）。训练 checkpoint 385个FP32张量，step59065；另取 Meta DINOv2-S 权重。HTTP 默认仅本机，不是 ROS2/Go2 SDK 完整桥接代码。
- `python benchmark/eval_evt_bench.py --evt-root /path/to/EVT-Bench --task stt --split-num 30 --split-id 0`：47集轻量闭环入口；需 EVT-Bench/Habitat/MP3D/HM3D/avatar。
- `python benchmark/eval_forktrack_bench.py --suite stt --sage3d-dir /path/to/SAGE-3D_Official --assets-dir /path/to/sage3d_assets`。另备 InteriorGS USDZ、碰撞网格、机器人/人形 USD，HF 只提供约188MB评测配方，不重托管全部3DGS场景；训练3.80TiB。不能仅凭下载模型就直接重现论文指标。

## 实验与评测对比

作者论文主模型（RGB-only）与公开基线必须分开。SR 成功判据包括终态朝向、可见性及1–3m距离；TR、CR依EVT协议。仿真首帧框来自真值掩码，真机由 Qwen3-VL-4B 一次定位。

| 评测 | 论文完整 TrackWAM SR / TR / CR（%） |
| --- | --- |
| EVT STT | 92.2 / 89.7 / 0.7 |
| EVT DT | 84.3 / 80.1 / 5.2 |
| EVT AT | 76.1 / 85.8 / 4.1 |
| ForkTrack STT | 49.0 / 87.4 / 6.1 |
| ForkTrack DT | 33.7 / 77.2 / 5.3 |
| ForkTrack BFT | 56.7 / 92.5 / 6.3 |
| Go2 真机 | 12/15（室内4/5、步道5/5、人群3/5）；TR97.2%，平均/P95 推理100.2/103.9ms |

论文367M在线参数、50.7G MAC/step、RTX4090 batch1 68.2ms（MiniCPM 94.3ms、ORTrack+PID 6.8ms：只比评测的 MLLM 方法更快，非所有算法最快）。消融：Action Only 63.1→并行预测89.4→完整92.2；去空间监督65.8、去未来特征85.8、复制最后特征85.7、单帧66.1、单向融合64.7。32帧4步→8帧4步82.7%/65.42ms，32帧2步91.4%/53.06ms。完美模拟UWB使SR92.5%、CR2.4%；0.5m/15°噪声下SR83.6%、CR8.3%，论文模拟无传感延迟。真机是 RGB-only FP16；100.2ms 是模型推理时延，不是整机控制周期。

| 公开 Starter v1 作者仓库复测 | SR / TR / CR（%） |
| --- | --- |
| EVT STT 1405 episodes RGB | 77.86 / 76.96 / 6.76 |
| EVT STT 1405 episodes RGB+UWB | 91.46 / 84.70 / 3.70 |
| EVT STT shard0 47 episodes RGB | 89.36 / 88.49 / 4.26 |
| EVT STT shard0 47 episodes RGB+UWB | 100 / 93.04 / 0 |

ForkTrack-Bench：912场景35,003 episodes（837训练场景34,103，75留出场景900）；STT、DT、BFT各300。DT按CIELAB一阶 Wasserstein 色彩距离五级改变衣服或身份，BFT 120组300条替代后续路线从共享历史分叉；清单本地核对训练和测试无交集，各套60场景，合集75。不要把BFT每个分支视为独立样本，按组比较两支同时成功及分支适应。论文附录C表H：DT一次Qwen3-VL-4B框SR@0.5 96.37%，43个选择性失败样本中UWB恢复33/43（有框33/34），不是全量恢复率。

## 局限与风险

- 官方项目首部按钮尚有 Soon 占位，但数据区实际有HF和ModelScope；仓库、模型卡确认 v1 已发布，完整模型/权重/训练代码仍待发布。论文胜率不可贴给公开基线。
- 论文 EVT STT 110失败中66为超距，33/66末10步累计运动不足0.15m却有正向指令；需另接里程计、停滞检测和碰撞保护。论文真机仅15个有明确初始化的试验，不能外推长时段随机人群、安全等级或G1。
- 本次核验原文全17页、官方代码和清单；未下载1.38GB权重、3.80TiB训练数据，未进行 PyTorch/Isaac/Habitat 或真机推理。许可证分别核对，第三方场景/人形资产仍遵循其原许可。

## 结论

TrackWAM 的核心是将预测目标空间状态用于闭环运动，不是让语言模型直接输出关节角；当前可复现路线以 v1 为准。

1. 先跑 sample clip 检查7航点、目标范围角度与速度解码，再接同版本仿真。
2. 正式指标按完整模型、v1 RGB、v1 UWB 三栏分别记录，固定全量分割或注明47集小片。
3. 用BFT共享前缀审计和配对分支结果，检查真实的预测增益。
4. 真机从独立底盘接口与限速/停止监督开始，模型推理、相机、RPC、实际运动分别计时。

## 关联页面

- [TrackVLA](./paper-trackvla.md) 与 [EVT-Bench 代码](./repo-wsakobe-trackvla.md)：原评测入口。
- [LightNav-0](./paper-lightnav-0.md)：以大规模数据做导航的对照。
- [世界动作模型](../concepts/world-action-models.md)：未来预测条件与动作专家的设计轴。
- [机器人导航工作流](../methods/robot-navigation-workflow.md)：由目标感知和局部SE(2)规划到本体执行的接口分工。
- [生成式世界模型](../methods/generative-world-models.md)：比较预测 latent 条件与视频生成式前向预测；公开 v1 不含论文的独立预测器。
- [导航纵深路线](../../roadmap/depth-navigation.md)：Stage 4 具身跟随。

## 参考来源

- [论文归档](../../sources/papers/trackwam_arxiv_2611_39292.md)
- [官方仓库归档](../../sources/repos/trackwam.md)
- [项目页归档](../../sources/sites/trackwam.md)
- [权重归档](../../sources/models/trackwam-v1-baseline.md)
- [数据归档](../../sources/datasets/forktrack-bench.md)

## 推荐继续阅读

- [ForkTrack-Bench manifests](https://huggingface.co/datasets/zgong313/ForkTrack-Bench/tree/ce41804b2514071ce37d4fb8df8a90e588b53148)
- [TrackVLA 原论文](https://arxiv.org/abs/2505.23189)
