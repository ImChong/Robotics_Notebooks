---
type: entity
tags:
  - paper
  - arizona-state
  - tactile
  - world-action-models
  - contact-rich
  - sim2real
status: complete
updated: 2026-12-24
project_id: 4dtac
arxiv: "2612.36281"
project: "https://haoming99.github.io/4DTac/"
code: "https://github.com/Haoming99/4DTac"
weights: "https://huggingface.co/Haoming99/4DTac"
related:
  - ./paper-flex-pi.md
  - ./paper-n0-twam.md
  - ./paper-sa-2603-23481-vtam-video-tactile-action-models-for-complex-phy.md
  - ../concepts/visuo-tactile-fusion.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
original:
  - ../../sources/papers/4dtac-arxiv-2612-36281.md
sources:
  - ../../sources/papers/4dtac-arxiv-2612-36281.md
  - ../../sources/repos/4dtac.md
  - ../../sources/sites/4dtac-project.md
  - ../../sources/models/4dtac.md
summary: "4DTac：用相机三维几何与夹爪正运动学生成伪触觉，并作为 WAM 的观测与预测流；UniVTAC 78.8%→82.8%，UR5 同配方配对设置 63.3%→73.3%（不显著）。MIT 代码公开，权重 CC BY-NC-SA 4.0。"
---

# 4DTac：由视觉几何想象触觉

[论文](https://arxiv.org/abs/2612.36281) · [项目页](https://haoming99.github.io/4DTac/) · [代码](https://github.com/Haoming99/4DTac) · [权重](https://huggingface.co/Haoming99/4DTac)

亚利桑那州立大学（Arizona State University）、Neural Motion Inc. 与 Physical AI Stealth Startup；Haoming Li、Yezhou Yang、Taha Shaheen、Xuechao Zhang、Tingyu Zhang、Heni Ben Amor、Yu Zhang、Xu Xie，2026-12-22 arXiv v1。

## 一句话定义

把夹爪接触面视为有几何先验的虚拟触觉传感器：从 RGB 和本体状态估计接触深度及剪切外观，让世界动作模型利用这一信号，部署无需触觉硬件，但**估计不是物理测量**。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| FK | Forward Kinematics | 正运动学，求两指垫位姿 |
| WAM | World Action Model | 联合未来观测和动作的模型 |
| MoT | Mixture of Transformers | 独立专家共享注意力 |
| VAE | Variational Autoencoder | 冻结视频编码与触觉编码 |
| FM | Flow Matching | 联合流匹配去噪 |
| RTC | Real-Time Chunking | 推理与执行重叠、动作块衔接 |
| TCP | Tool Center Point | 工具中心点 |

## 为什么重要

没有指尖传感器时，遇到遮挡和细小误差，单看 RGB 难判断夹爪是否贴合物体。4DTac 将几何、夹爪状态与时序联系起来，为[视触觉融合](../concepts/visuo-tactile-fusion.md)和[接触丰富操作](../concepts/contact-rich-manipulation.md)补充低成本归纳偏置，而非宣称视觉能够替代一切物理触觉。该工作扩展 [Flex-π](paper-flex-pi.md)，复用 [N0-TWAM](paper-n0-twam.md) 的触觉专家。

## 核心原理

### 三阶段

1. **Stage 0 离线教师：** 在已知对象网格、位姿及指垫 FK 的仿真里，从虚拟 gel 相机光栅化物面。用指垫相对高度场及法向得到接触深度 d，用同一压入量求 Poisson 剪切场 sx、sy。两块 128×128×3 指垫 tile 组成 256×256 画布，上排两块、下排填 -1。剪切增益利用仿真 UniVTAC 统计校准一次；不是直接测量力、摩擦、滑移。Stage 0 的特权信息不进入部署。
2. **Stage 1 几何学生：** 冻结 MoGe-3，从头部/固定相机与腕相机 RGB 估计点图，将点和法向转入各指垫坐标系；每视角 14×14×2 = 392 token，每个 7 项（平均三维位置、三维单位法向、有效比例）。头视角取指垫附近窗口（UniVTAC 96×96），腕视角全帧；相机尺度校正按数据集处理。18 个有效运动学条件包括 14 项双指垫位姿与当前/历史最小、最大开度及当前相对最小值。每视角 8 个 learned query 池化成 192-D 视觉特征，并编码相对第一帧变化；融合运动学后用 64-D 系数解码 64×3×32×32 基底、4 倍上采样及 FiLM 残差细化。1.9M 参数模型，损失分别约束接触与无接触区 L1、剪切、Sobel 边缘及平均深度。以任务均值作对照的 held-out contact-L1 skill 为 UniVTAC .578、LIBERO .738，非新任务泛化。
3. **Stage 2 触觉 WAM：** 冻结 renderer、Wan2.2 VAE、文字/DINOv3/点图编码器。9 帧画布变成 3 个 latent 时刻，每时刻 64 token、共 192；视频 V、DINO D、点图 P、触觉 T、动作 A 联合注意力。约 5B 视频、1B 动作、1.03B 触觉专家（30 层、width 1024）全量后训练。触觉专家从 N0-TWAM 初始化，其超过 30,000 小时的预训练数据包含真实触觉；因此无触觉硬件部署不等于所有训练均不依赖触觉。首个 latent 为条件，后两个是预测目标，触觉 flow loss 权重为 1。

```mermaid
flowchart TD
    A["仿真网格与物体位姿"] --> B["Stage 0: 几何教师 d, sx, sy"]
    C["RGB 与夹爪正运动学"] --> D["MoGe-3 / 指垫坐标格点"]
    B --> E["Stage 1: 1.9M renderer 监督"]
    D --> E
    E --> F["冻结 renderer 生成当前及训练未来画布"]
    F --> G["Wan2.2 VAE 触觉流"]
    H["RGB / DINO / 点图 / 动作"] --> I["Stage 2: MoT + Flow Matching"]
    G --> I
    J["N0-TWAM 触觉专家初始化"] --> I
    I --> K["动作块与预测流"]
```

### 接口与时间尺度（论文表18、公开参考实现）

| 层 | 输入/输出 | 实际边界 |
|---|---|---|
| UR5 观测 | 两路 512×512 RGB，组合 448×512；MoGe-3 估计深度；8-D 本体状态 | 30 fps 相机；状态为偏置后 pinch 位置3、连续旋转向量3、两指开度2 |
| 几何 renderer | 每次 tactile_vis 为 2×392×7；tactile_cond 传 26 维 | 源码 `--cond-keep geom` 仅保留索引 0–13、14、16–18 共18维，其他8项乘 mask 清零 |
| WAM | 32×7 动作，4 flow steps | 前6维增量，平移0.05m/单位、旋转0.5rad/单位，末维0–1开度；论文推理中位723ms、p95 735ms，两张RTX4090（policy/MoGe-3），约1.4Hz |
| 执行 | UniVTAC每块4步、LIBERO每块10步；UR5中位14步/块 | UR5 20Hz 动作、125Hz servoJ；不是 125Hz神经模型 |

源码接口的 `real/policy_server.py::PolicyRunner.stream_kw` 对真实机器人设置 `present_tactile=True, joint_tactile=False`，即当前触觉为条件而非未来触觉联采。与论文 §3.4 概括所有流联合去噪的表述有区别；公开参考实现不是论文实验的完整监督栈。LIBERO 启动脚本有独立 joint 参数，训练配置允许 stream dropout。不能把参考服务器的模式无条件反推为论文所有评测的模式。

## 工程实践

### 源码运行时序图

固定版本 [c4e11d5](https://github.com/Haoming99/4DTac/tree/c4e11d5cb9d1ad512338d7e2af8dbb0867fd349e)，真实机器人参考部署 `real/run_robot.py`、`real/policy_server.py`、`real/robot/{convention,tactile,executor}.py`、`flexpi/src/flexpi/models/visual_tactile_encoder.py`。入口先检查服务流配置、TCP 和 checkpoint；据实绘制参考 client/server—not 动作仿真复现。

```mermaid
sequenceDiagram
    participant O as Observer
    participant M as MoGe-3
    participant T as PseudoTactile
    participant P as PolicyRunner
    participant R as Frozen renderer
    participant F as FlexPi
    participant E as StreamingExecutor
    O->>O: add_state every executed tick
    loop 每次重规划
        O->>M: observe current RGB
        M-->>O: predicted depth
        O->>T: build depth and FK history
        T-->>O: vis 2x392x7 and cond26
        O->>P: ZeroMQ infer request
        P->>R: render current contact
        R-->>F: VAE tactile context
        P->>F: infer_action four flow steps
        F-->>P: normalized action chunk
        P-->>O: actions_raw7 32x7
        O->>E: splice rows at frontier
        E->>E: 20Hz actions / 125Hz servoJ
    end
```

实现细节：`causal_features` 算出历史统计，`VisualTactileRenderer._state` 在 MLP 前应用保存的 cond_mask；`PolicyRunner.infer` 校验张量形状有限性、归一化状态、调用 `infer_action` 并反归一化，回传动作块。执行器独立线程测量状态并余弦拼接新块、插值关节目标；不代表物理触觉闭环。参考代码不是完整安全栈，不以真机方式测试。

## 实验与评测 / 方法对比

作者数据；百分比和试验分母区分。

| 协议 | flex-π | +4DTac | 解释 |
|---|---:|---:|---|
| UniVTAC 八任务均值 | 78.8% | 82.8% | 每任务100 seed；有效780/786，成功612/649；相同有效 seed 中仅 4DTac 成功52、仅 baseline 成功21，McNemar p=.0004 |
| LIBERO | 98.5% | 98.7% | 40×50，4DTac 1974/2000；不同报告 checkpoint，无配对因果结论 |
| LIBERO-Plus | 88.6% | 92.3% | 10030变体，每个1次，按任务数加权；Noise 未进入 renderer 的 MoGe-3 输入 |
| UR5 三任务均值 | 63.3% | 73.3% | 38/60→44/60，Fisher p=.33，未达显著 |

UniVTAC 报告排除第一次动作前环境故障；把失败启动计入则 76.5%→81.1%。TacDyn-WAM 真仿真触觉 81.5%、N0-TWAM 单任务 specialist 84.5%（不同预训练/每任务模型）；N0-TWAM 发布多任务模型重评 74.1%。Put Bottle in Shelf 11.1→30.0，Grasp Classify 98.8→94.3，不是所有任务改善。四任务使用 27.9mm 抓取阈值而非 UniVTAC 发布的 27.5mm。

Code-as-Policies 是另一实验：八个任务离线写好代码控制器，冻结 ResNet-18 + ridge 得到插头偏移等接触量；相同有效 seed 下固定默认值64.0%→推定接触量97.4%，并非同一训练策略，也不等于任意任务97.4%。真机代码控制器平均95%（100/95/90），没有无4DTac对照。

Phoenix-MWA 加触觉的报告结果 LIBERO99.05%、LIBERO-Plus95.53%（不做测试期指令归一化约95.0%），同时用了指令对比损失和 WiSE-FT。去掉指令对比损失、同插值系数的配对模型，全体变体 +0.34pp（182/148，p=.069），预先定义的 9 类基础任务 2496 接触变体 +1.52pp（87/49，p=.0014）。附录 LIBERO-Pro 独立训练 8000 试验 67.34% 对发布 checkpoint 66.50%（p=.002）。

### Sim2Real 与触觉替换边界

- UR5 CB3 + Robotiq 2F-85，两台 D435if 只读彩色。MuJoCo twin 以真实标定几何/相机近似，无真机物理参数辨识；仿真500Hz、动作20Hz。2500成功示范（方块500、纸杯1000、插充电器1000），1127968帧；布局随机、光照纹理相机固定。训练和部署点图均为 MoGe-3。无真机示范微调，不代表无需标定、无需先验或跨工位直接使用。
- 每任务20次且释放后稳定3秒才算成功。方块95→100、纸杯75→85、插插头20→35（+1、2、3次），显著性不足。
- [VTAM](paper-sa-2603-23481-vtam-video-tactile-action-models-for-complex-phy.md) xArm6 薯片数据为开放环替换：固定假定形状、夹爪闭合量估计压入，并以每 episode 一张真实无接触帧作为背景；54 步30Hz预测误差接近真实触觉，多数优于空白，但不是 held-out 或真实控制验证。
- 消融每项只有一次训练：仅接触82.0、无独立expert80.7、仅未来80.4、仅输入81.2、仿真传感器80.6、图像直接预测80.5，完整82.8。没有无触觉但同N0初始化/同容量的专家对照；预测未来触觉的单独收益不显著。

## 结论

- 3D几何感知可把接触先验转成虚拟触觉，降低部署对指尖传感硬件依赖。
- 主方法是预训练多流 WAM 的新增条件与监督，而非力控闭环或真正测力。
- UniVTAC 同配方配对实验有显著提升；真机样本尚不足以证明稳定收益。
- 公开代码 MIT，公开 renderer/策略权重 CC BY-NC-SA 4.0；第三方组件另行核对许可。不能据此假定商业可用。
- 先复现一项仿真任务的有/无触觉配对对照，再比较延迟与故障分布；平台约束优先，而非直接部署参考真机脚本。

## 局限与风险

教师需要仿真准确几何、位姿与视图；画布不涵盖摩擦、真实滑移、力或材料属性。相机遮挡/深度尺度误差及夹爪标定可能影响接触判断。模型大、作者训练每个 Stage2 8×H200约18h，renderer单GPU约2h（UniVTAC文档约2.3h）；部署示例两4090，不能推断 8GB GPU可跑。参考服务器默认 loopback、无认证；未完整复现作者保护栈。全文结论、代码/模型卡皆有一手来源，但未下载大权重、未跑GPU评估或控制真机。

## 关联页面

- [Flex-π](paper-flex-pi.md) / [N0-TWAM](paper-n0-twam.md)：骨干与触觉专家来源。
- [VTAM](paper-sa-2603-23481-vtam-video-tactile-action-models-for-complex-phy.md)：真实触觉策略的开放环替换。
- [视触觉融合](../concepts/visuo-tactile-fusion.md)、[接触丰富操作](../concepts/contact-rich-manipulation.md)。
- [生成式世界模型](../methods/generative-world-models.md)、[动作块](../methods/action-chunking.md)、[操作任务](../tasks/manipulation.md)。

## 参考来源

- [25页论文归档](../../sources/papers/4dtac-arxiv-2612-36281.md)
- [固定版本源码与文档](../../sources/repos/4dtac.md)
- [项目页](../../sources/sites/4dtac-project.md) · [模型卡](../../sources/models/4dtac.md)

## 推荐继续阅读

- [WAM 多流基线](paper-flex-pi.md)：比较是否实际联合预测未来。
- [N0-TWAM](paper-n0-twam.md)：辨析真实触觉监督与传感器免部署。
