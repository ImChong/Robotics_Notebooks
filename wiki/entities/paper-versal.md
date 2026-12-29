---
type: entity
project_id: versal
project: https://latentversetech.com/blog/versal.html
code: https://github.com/LatentVerseTech/Versal
weights: https://huggingface.co/LatentVerseTech/versal9b
tags: [paper, vla, wam, cross-embodiment, robot-agent, latentverse]
status: complete
updated: 2026-12-29
summary: "Versal用公开清洗轨迹21446h训练，双相机冻结坐标TCP动作50×38与20D本体；9B真机YAM92.7%、未见两本体52.5%，4B少样本精细操作91.3%；代码/权重非商业许可，托管API需Key。"
original:
  - ../../sources/papers/versal_technical_report_202612.md
sources:
  - ../../sources/papers/versal_technical_report_202612.md
  - ../../sources/sites/versal.md
  - ../../sources/repos/versal.md
related:
  - ../methods/vla.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - robodojo.md
---

# Versal：跨具身、细粒度语言可控的通用机器人操作模型

## 一句话定义

把不同机械臂的指尖轨迹统一到冻结的头/腕相机坐标，用带几何标定的语言动作学习和50×38末端轨迹，通过低频 agent 指挥高速策略执行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TCP | Tool Center Point | 指尖接触中心，而非机械法兰 |
| EEF | End Effector | 末端位姿 |
| UAM | Unified Action Model | 16B统一多专家架构 |
| CFG | Classifier-Free Guidance | 语言条件引导 |
| MoT | Mixture of Transformers | 多种专家联合注意力 |
| DAgger | Dataset Aggregation | 在策略执行时收集纠正 |
| IF | Instruction Following | 轨迹级指令遵循分 |

## 为什么重要

跨机器人学习若直接输出每台机器不同的关节顺序/运动学，就难以共享技能；Versal将机器人特定IK和驱动置于模型外，使用共同的视觉几何与指尖TCP。在同一场景变化抓点、方向和动作品质，避免终态成功掩盖语言不遵循。

| 核心信息 | 内容 |
|---|---|
| 机构 | 潜界科技（LatentVerse） |
| 报告 | [2026年12月技术报告](https://latentversetech.com/assets/docs/versal_technical_report.pdf)，25页，LatentVerse Team |
| 核心贡献者 | Jianke Zhang、Gu Zhang、Ye Wang、Jinlong Wu、Zhen Wei、Xiangbin Wei、Boyan Xing、Pengzhen Ma、Yongkun Yang、Yuzheng Chen、Zixuan Hu、Yucheng Hu |
| 资源 | [官方博客](https://latentversetech.com/blog/versal.html)、[GitHub](https://github.com/LatentVerseTech/Versal)、[托管API](https://versal.latentversetech.com)、[VersalScope](https://github.com/LatentVerseTech/VersalScope) |

## 核心原理

### 1. 数据与网络

21,445.7小时清洗后公开轨迹（包含仿真数据，不计重复caption）；视频/状态rigid lag1校齐，URDF temporal PnP与人工确认指尖TCP、相机内外参；原子clip由专有多模态模型细粗标注、删除不可描述的停顿与采集习惯，q99相邻位移对齐0.015–0.025m/step。公开数据并不等于标注模型、处理完整语料全部开放。

4B/9B使用Qwen3.5-VL（24 Gated DeltaNet+8 Full Attention）与32层AdaLN action expert；16B采用BAGEL语义/Dorsal与Action三专家，冻结FLUX VAE，先世界模型预训练再联合动作。训练噪声未来目标VAEtgt被下游屏蔽，控制时Dorsal只对纯噪声VAE1和干净起始帧单次forward，缓存视觉条件后动作做10 Euler步；不在每次动作推理内完整生成未来视频。

```mermaid
flowchart TD
    D["公开轨迹：时间对齐与清洗"] --> C["URDF PnP、TCP、标定"]
    C --> L["原子细粗语言和速度对齐"]
    L --> T["共享双相机TCP动作学习"]
    I["当前头与左右腕RGB、起始头图、语言"] --> V["视觉语言专家"]
    S["20D实测TCP与相机标定"] --> A["动作专家"]
    V --> A
    V --> WM["16B单次Dorsal未来条件"]
    WM --> A
    T --> A
    A --> H["50乘38归一化动作块"]
    H --> R["反归一化并恢复绝对相机系TCP"]
    R --> K["本体适配IK及受控执行"]
    K --> I
```

### 2. 逐维输入输出

| 张量 | 零基索引和含义 |
|---|---|
| 20D 未归一化本体 | 0–2右TCP xyz(m)，3–8右rot6d，9右夹爪opening；10–12左TCP xyz，13–18左rot6d，19左夹爪 |
| 38D动作每行，腕支路 | 0–2右腕系Δxyz，3–8右Δrot6d，9右夹爪；10–12左腕系Δxyz，13–18左Δrot6d，19左夹爪 |
| 38D动作每行，头支路 | 20–22右头相机系Δxyz，23–28右Δrot6d，29–31左Δxyz，32–37左Δrot6d；共享前述夹爪 |
| 几何条件与图像 | 头 K 4D=[fx/W,fy/H,2cx/W−1,2cy/H−1]；每腕4D内参+9D外参（3平移、6旋转）；右腕vit2、左腕vit3可缺省；当前头vit1及固定子任务起始vit0/16B VAE；文字 |

Rot6D取旋转矩阵前两**行**（非列）。动作块各目标相对同一查询TCP而非逐步增量积分，默认 camera 分支可以缺腕标定；wrist分支恢复需要相机到TCP外参，主动移动头也冻结chunk-start坐标。q01/q99只作用于动作（非本体），夹爪单独裁剪。输出仍需机器人IK、关节顺序、频率、碰撞和物理约束验证。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as Local Web Studio
    participant W as VersalWebState
    participant E as VersalEngine
    participant P as Flash or Standard inferencer
    participant A as Action expert
    U->>W: POST /api/predict_action
    W->>E: predict_action with RGB text proprio calibration
    E->>P: prepare inputs and fixed sequence
    P->>P: encode prefix and cache observation
    P->>A: ten step action generation
    A-->>P: normalized action chunk
    P-->>E: 50 by 38 tensor
    E-->>W: normalized chunk and latency
    W-->>U: JSON result
    Note over E: SDK callers can separately invoke decode_action_chunk
```

基于 `web/server.py`、`inference/loader.py`、`inference/inferencer.py` 等实查；Web Studio返回归一化动作，不直接控制真实电机。

## 工程实践

- 官方代码库含自有数据适配、FSDP后训练、CLI/Python/Web Studio及模型导出。4/9B支持Flash（CUDA13、专用CUDA扩展、尺寸/标定条件；不满足可回退Standard），16B Standard。执行时检查 `speed_mode`。
- 三款HF开放权重、代码及权重CC BY-NC 4.0。官方模型卡声称BF16，实查9B revision ddce17e3 的 HF safetensors 元数据为F32、38.095GB，loader逐tensor转BF16；4B11.34GB、16B约37.75GB含AE。磁盘与显存不同，4B官方约12GB最低显存，8GB卡不能按名字推断可直接运行。
- **2026-12-29 版本更新：** [Versal-4B 500k BF16 checkpoint](https://huggingface.co/LatentVerseTech/versal4b/commit/74ef35ce3b2f0710912f6fdcf04c0f458e1c1cbe) 更新三份分片（LFS SHA256 均变、总量仍约11.34GB、配置与归一化统计文件未变），此前 revision 为 6416545f。此次仅权重更新，9B/16B revision 不变，代码 HEAD 仅报告链接展示变化；未见对新版 4B 的单独评测，发布报告中的结果不视为本次实测。
- 托管API公示普通账号需要登录及Key、一次性2000次预测；选择model_id/revision/robot_profile_id，POST请求202是已受理，不是已完成，轮询成功后读取绝对关节轨迹 positions 和 time_from_start。仅YAM有官方一键Driver，其他需适配。托管夹爪用closure（0开1闭），本地模型使用opening，不能照搬数值。未登录、未调用收费预测或真机。
- [VersalScope](https://github.com/LatentVerseTech/VersalScope) README说明IsaacSim/Lab/cuRobo与RoboDojo场景资产、WebSocket 25Hz/E16；未运行仿真。
- 部署需独立标定与安全验证，模型查询Hz并非控制环Hz。详细入口、版本见[代码档案](../../sources/repos/versal.md)。

## 跨本体与少样本评测对比

| 实验 | 结果及条件 |
|---|---|
| 9B真实22任务 | YAM已见92.7%；Tianji50.9%、LimX54.1%未见两机器人均52.5%，每平台每任务10次，无目标机器人后训练。另两机器人定性演示 |
| VersalScope仿真 | 360原子任务，42场景、180 IID/180 OOD，ARX1080/Franka360/Tianji360，共1800次；SR16.1/8.9/7.5%，ARX OOD9.3%；对照多为RoboDojo专项后训练，关节输出跨本体不可用 |
| 4B精细YAM | 四任务各10 SFT+40 DAgger纠正，1000优化更新，14.8分钟平均有效示范时长（非训练时长）；0→38.8→91.3%，π0.5终点53.8%；每任务每设置20次 |
| Astra双系统 | 整理桌面208→131s；原RoboDojo42任务×3布局126次，45→51完成，205→146.6s（1.40×），40.3→25.3 VLM calls/ep |
| 双坐标消融 | YAM同本体：头分支90%抓取/45%笔交接，腕分支90%/75%；每头40/20次，不等于所有精细动作均达到该值 |
| 推理RTX PRO6000 | 20次中位、2次预热，包含图像、十步Euler、主机FP32返回，4B无CFG58.13ms/有CFG74.02ms，9B68.90/89.21ms，16B229.62/283.25ms。30.40×相对4B CFG4 eager，不是所有硬件或机器人的提速 |

## 结论

共享指尖TCP和精细语言是跨具身操作的关键接口，模型性能仍取决于标定与目标物理执行能力。

- 选相机参考系、固定子任务起始图像、row-6D、准确TCP及mask，不随每步错误变换。
- 38D动作分两个参考表达，先反归一化后恢复绝对目标，不累计。
- 零样本真实基准只验证三款量化平台；精细四任务的91.3%依赖纠正后训练。
- 延迟必须分别测策略块、执行频率、IK、通信与制动。
- 开源权重许可为非商用，托管适配覆盖与额度需实查账号。

## 局限与风险

作者结果未独立复现，真实任务与硬件范围有限；仿真中绝对SR、同场景反事实和跨本体精细插装仍低。持续自进化是拟议方向，不是长期实证。HF元数据、README的dtype描述存在差异。未加载大权重或发起远端预测，未验证实际机器人SDK执行能力。

## 关联页面

- [VLA](../methods/vla.md)、[机器人Agent Harness](../methods/robot-agent-harness.md)
- [具身评测](../methods/embodied-agent-benchmarking.md)、[RoboDojo](robodojo.md)

## 推荐继续阅读

- [技术报告](https://latentversetech.com/assets/docs/versal_technical_report.pdf)、[官方博客](https://latentversetech.com/blog/versal.html)、[官方代码](https://github.com/LatentVerseTech/Versal)。

## 参考来源

- [技术报告归档](../../sources/papers/versal_technical_report_202612.md)
- [博客与API归档](../../sources/sites/versal.md)
- [代码及权重归档](../../sources/repos/versal.md)
