---
type: entity
project_id: heron-e0
arxiv: "2612.44790"
project: https://scalabot.noetixrobotics.com/blog/heron-e0
code: https://github.com/Noetix-Robotics/HERON-E0
tags: [paper, noetix, humanoid, loco-manipulation, vla, motion-pretraining]
status: complete
updated: 2026-12-30
original: ../../sources/papers/heron_e0_arxiv_2612_44790.md
sources:
  - ../../sources/papers/heron_e0_arxiv_2612_44790.md
  - ../../sources/repos/heron-e0.md
  - ../../sources/sites/heron-e0.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/vla.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-champ-2611-30449.md
  - ./paper-humano-benchmark.md
  - ./scalabot-heron-world-model.md
summary: "统一人类与机器人运动到标准骨架的64维潜空间，通过未来运动预训练与目标本体微调学习技能，配合三维交互定位和任务进度选择连接全身控制。"
---

# HERON-E0：面向人形移动操作的统一技能学习 / HERON-E0: Scaling Unified Skill Learning for Humanoid Loco-Manipulation

## 一句话定义

约一万小时跨本体运动记录统一为全身运动潜码，训练 System 1 预测未来动作，再按目标本体与任务微调；System 2 负责生成空间交互目标、选择子任务，System 0 负责跟踪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉、指令、本体状态条件动作生成 |
| VLGA | Vision-Language-Goal-Action | 在 VLA 基础上加入空间交互目标 |
| DiT | Diffusion Transformer | 流匹配动作专家 |
| GRPO | Group Relative Policy Optimization | 训练进度条件子任务选择器 |
| FK | Forward Kinematics | 将参考关节运动变为可比较的端点位置 |
| TCP | Tool Center Point | 工具中心，不等同于腕关节原点 |

## 为什么重要

| 项目 | 内容 |
|---|---|
| 机构 | 松延动力（Noetix Robotics）Scalabot |
| 论文 | 2026-12-28 arXiv:2612.44790v1；Puyue Wang、Zhiliang Zhu 共同一作 |
| 适用 | 跨本体运动预训练、单本体微调、分层全身移动操作 |

轮式机械臂和人类视频能提供腕路径、底座路径，但没有目标人形机器人的电机命令。HERON-E0 使用这些观察量作为约束学习全身运动先验，而不是把所有数据直接塞进同一种原生动作空间。

## 核心原理

### 两条训练和部署路径

1. **统一 S1 运动预训练**：规范化时间、坐标、单位与四元数顺序；对可直接映射的全身参考重排/重定向，部分观察用腕/TCP 或根路径约束运动补全。骨盆3D+四元数4D+29关节构成36标量；对生成参考做软 L1 端点残差、限位、足部保持、时序及自碰撞检查后统一编码为64D SONIC latent。没有观测到的关节运动是估计值，不是源数据真值。约10,000小时录制数据不包含离线文本生成运动。
2. **未来运动预测**：固定32×64 latent 目标；VLM 编码可用图像和语言，动作 DiT 另接状态、目标条件，条件流匹配预测速度场。随机选择四种输入配置、独立掩蔽本体状态（消融概率20%）。同一预训练检查点初始化后分别全量微调目标本体与任务，仿真可输出原生动作，G1/N3 等人形部署使用运动潜码。
3. **E0-Ground**：Qwen3-VL 2B/4B/8B 全参 SFT，接收1–7张有序 RGB 与操作意图，输出第一张相机的米制 XYZ 与交互模式/方向。推理不需内外参作为网络输入；执行时仍需已标定的相机到机器人基座变换，再映射为具体策略的目标。AFFORA-4M 包含4,007,305训练例，其中多视角1,706,631；独立 LiDAR AFFORA-Bench 401场景4,000例。
4. **E0-Select**：根据当前观察、交互点和方向、任务目标及执行历史，挑选满足物理前提与指令顺序的子任务。训练为固定图像的离线选择 rollout，答错终止；GRPO 奖励连续正确前缀及完成，并用交换候选顺序的一致前缀奖励降低顺序偏置。真机长程 S2+S1+S0 联合评估仍是未来工作。

```mermaid
flowchart TD
    D["人类视频运动、机器人操作、导航和全身参考"] --> R["对时、坐标规范及观测端点映射"]
    R --> K["标准骨架运动补全与运动学验证"]
    K --> L["固定运动编码器：32×64 latent"]
    L --> PRE["System 1 条件流匹配预训练"]
    PRE --> S1["目标本体与任务微调的 S1"]
    O["有序 RGB、动作查询与任务进度"] --> G["E0-Ground：参考相机系交互点及方向"]
    G --> S["E0-Select：子任务选择"]
    G --> X["相机到基座标定与目标映射"]
    X --> S1
    S --> S1
    B["本体、视觉与语言"] --> S1
    S1 --> S0["System 0 跟踪运动潜码与手控制"]
    S0 --> F["任务反馈"]
    F --> O
```

## 源码运行时序图

**不适用。** 2026-12-30 [官方 GitHub 固定提交](https://github.com/Noetix-Robotics/HERON-E0/tree/67f9f08cb0a34d2c2c4c449ae76f24b7ec1bbac7) 只有 README 与宣传图片，训练、推理代码和权重待发布，未见数据集下载或仓库 LICENSE。上图为论文方法图，不是实际函数调用时序。

## 工程实践

| 论文表9 | Noetix N3 | Unitree G1 |
|---|---:|---:|
| 动作预测步数 | 32 | 32 |
| 动作采样频率 | 30 Hz | 50 Hz |
| 重规划步进 | 最小8步（约267 ms） | 固定26步（520 ms） |
| 名义重叠 | 24步（800 ms） | 6步（120 ms） |
| 全身跟踪推理 | 50 Hz | 50 Hz |
| 电机关节目标更新 | 1000 Hz | 500 Hz |

- G1 S1 输入语言、单张256×256 RGB、43D本体状态；输出每步64D body latent +14D Dex3 双手命令，32步共2,496标量，未来块覆盖640ms。前26步执行，后6步为下一动作块前缀。S0 解码 latent 与最近10帧本体反馈为关节目标偏差，按默认关节位置、索引映射和尺度得到期望位置，手命令独立重排直发。500Hz motor loop 与50Hz tracker 分开（比值10）。
- N3 的最小 stride 是名义重规划约束，不能直接断言每次模型推理完成均在267ms内；论文未给 p99 端到端延迟。G1 同理，520ms 是重规划周期，不是神经网络推理耗时。
- 示例验收：对同一 scene 记录 reference camera frame 时间戳、外参、目标距离和 observation age，按关节顺序及手控制约定复核，分别评价定位、跟踪、阶段成功与端到端结果；不要用归一化 latent MSE 替代实际物理成功率。

## 实验与评测

| 条件（作者报告） | 结果与边界 |
|---|---|
| G1五项真机每任务10次（表11） | 无运动预训练36/50（72%），全示范预训练45/50（90%），半示范36/50（72%）；每任务分别微调2轮，外部基线微调3轮；插花半示范60%低于无预训练80% |
| N3真机三任务，每任务10次（表10） | 21/30（70%）对 Ψ0 18/30（60%）；跨房递水3/10低于 Ψ0 4/10 |
| RoboCasa-GR1 24任务（表4） | 60.1% 对 ABot-M0 58.3%；半示范500条/任务共41.8h，58.9% 对等数据 GR00T N1.7 35.6%；仿真 |
| HUMANO / Plus（表5） | Per-Suite八套策略、每任务每条件25回合；任务等权 ID35.0%、OOD23.6%，CHAMP为33.4%/19.4%；不是100任务同单策略，也非真机 |
| 室内导航真机5路线（表6） | 94.0% vs GR00T N1.7 88.0%，导航路径点策略经微调 |
| 文本与稀疏目标动作生成（表7–8） | MPJPE 38.9mm /119.8mm，对相应参考的一致性 |
| 3项真机操作空间目标（表12） | VLA86.7%→VLGA100%；另一个独立玩偶抓取试验5/10→8/10；不混同五项全身任务 |
| E0-Ground（表13） | 8B Acc@5cm 15.60%、@10cm 39.95%、@50cm 98.28%，均距0.16m，仍有精细接触问题 |
| E0-Select（表14） | MomaGraph-Bench 四选一75.2%，序列73.3%；选择题指标非真机执行成功率 |

**官方数字不一致**：[中文博客](https://scalabot.noetixrobotics.com/blog/heron-e0#sec-2-2) 的 Per-Suite ID任务33.60%、套件35.4%、OOD22.84%，不同于 arXiv 表5的35.0%、37.2%、23.6%；博客还列联合微调 ID32.24%、OOD23.96%。两份口径未解释差异，保留并分别引用。表3标题称真机，但§5.1.2正文使用 RoboCasa-GR1 示范，按该段仿真设置阅读，不把表3另记为真机结果。

## 对比与消融

300h预训练数据采样 Robot:Ego 4:1 在七个比率中真机平均84%最佳（1:1 70%、8:1 78%）；不把最佳比例泛化为其它任务/数据规模。RoboCasa 同样300h、99,029更新、batch512的消融，latent目标55.7%，比 SMPL 与源坐标分别高2.1/3.9个百分点；联合两种 input mask 从52.4%升55.7%。与 CHAMP、WholeBodyVLA 等相似地利用运动先验，但 HERON-E0 强调跨源统一36标量骨架和64D latent监督，也单独建模交互定位与子任务选择。

## 局限与风险

- 数据源被统一的是轨迹表示，跨本体仍需目标平台微调；不代表零样本兼容任意本体。
- 运动补全、几何标定、有遮挡的预测和本体跟踪均可能产生误差；3D目标不是可执行接触约束或安全证书。
- 作者报告的小样本试验未独立复现；S2完整长程控制、失败恢复的系统级真机验证仍为后续方向。
- 代码、权重、AFFORA数据尚无可运行/可下载入口；各上游数据和模型许可应独立核验。

## 结论

运动预训练与显式空间目标在有限的真机条件下均有价值，但现阶段更适合作为统一 S1 表征与部署接口的研究参考。

- 保持 S0 的 tracker 固定，对照预训练和目标输入的实际提升。
- 精确对齐动作重叠、状态时间、相机和手部关节合同。
- 分开比较 N3 与 G1 的频率、任务、微调设置；不要把论文仿真榜单与博客数字混用。
- 代码发布后再尝试复现；等待长程系统实验，不从单技能推算组合成功率。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [VLA](../methods/vla.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [CHAMP](./paper-champ-2611-30449.md)
- [HUMANO](./paper-humano-benchmark.md)
- [Scalabot HERON-World Model](./scalabot-heron-world-model.md)：独立研究，同品牌不等同于同一世界模型。
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [论文原文归档](../../sources/papers/heron_e0_arxiv_2612_44790.md)
- [官网博客归档](../../sources/sites/heron-e0.md)
- [代码发布状态](../../sources/repos/heron-e0.md)

## 推荐继续阅读

- [arXiv 全文](https://arxiv.org/html/2612.44790v1)
- [官方技术博客](https://scalabot.noetixrobotics.com/blog/heron-e0)
