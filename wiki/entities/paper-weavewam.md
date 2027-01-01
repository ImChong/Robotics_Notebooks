---
type: entity
project_id: weavewam
arxiv: "2612.48085"
project: https://guanjiechen118.github.io/WeaveWAM/
tags: [paper, wam, manipulation, egocentric, flow-matching, moe, real-robot]
status: complete
updated: 2027-01-01
summary: "WeaveWAM 用公开人类和机器人数据四阶段训练31B因果WAM，稀疏目标刷新和动作专用KV路径使单5090 30Hz双臂执行成为可能。"
sources:
  - ../../sources/papers/weavewam-arxiv-2612-48085.md
  - ../../sources/sites/weavewam-project.md
original:
  - ../../sources/papers/weavewam-arxiv-2612-48085.md
  - ../../sources/sites/weavewam-project.md
related:
  - ../methods/action-chunking.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
  - ../concepts/flow-matching-embodied-policy.md
  - ./paper-fast-wam.md
  - ./paper-riemann-1.md
  - ./robotwin.md
  - ./robodojo.md
---

# WeaveWAM：公开人类与机器人数据的因果世界动作模型

[论文](https://arxiv.org/abs/2612.48085) · [项目页与真机演示](https://guanjiechen118.github.io/WeaveWAM/)

## 一句话定义

用约31B的稀疏视频骨干及小型动作分支，把视觉目标和动作条件未来预测解耦，训练时学习世界动力学，部署时跨多个闭环动作块复用稀疏目标而不生成未来视频。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合预测世界与动作 |
| MoE | Mixture of Experts | 稀疏激活的视频专家 |
| MoT | Mixture of Transformers | 专用动作分支共享注意力空间 |
| PRoPE | Projective Relative Positional Encoding | 据论文摄像机外参相对位置编码 |
| EEF | End Effector | 末端位置与朝向 |
| NFE | Number of Function Evaluations | 去噪前向次数 |
| W4A16 | 4-bit Weight, 16-bit Activation | 此处选择性量化视频路由专家 |

## 为什么重要

公共人类视频相机头动、灵巧手和机器人的夹爪/动作表示都不同；同时每次重规划生成整段未来视频会提高延迟。WeaveWAM 将两类时间尺度分开，视觉目标按秒刷新，动作每块用最新三路图像。与 [Fast-WAM](./paper-fast-wam.md) 的无未来视频控制相关，但这里保留显式自生成目标，也用动作监督未来视频。

## 核心机制

```mermaid
flowchart TD
    A["60k+小时公开人类视频"] --> B["头动补偿 58D 双手与审计字幕"]
    B --> C["阶段1 视频与动作联合因果流匹配"]
    C --> D["阶段2 跨本体 开度及目标潜变量"]
    D --> E["阶段3 实测EEF 10D/20D"]
    E --> F["阶段4 安装平台及任务后训练"]
    F --> G["初始观测生成视觉目标"]
    G --> H["实时观测与目标缓存"]
    H --> I["动作去噪 不生成未来视频"]
    I --> J["执行动作块并观察"]
    J --> H
    J --> G
```

- 58D人手表示为双腕6维位置、12维旋转及40维手关节。阶段1每块首相机位姿锚定手腕，径向tanh压缩外参平移（1m）保证注意力条件数有界；静止相机情况下退化为恒等，阶段2去掉该编码并适配残余头动。
- 公开原始视频约60k小时，筛后17.38M事件（约45.6k事件小时）。Stage2 27接口1284万窗口，Stage3 17公开源150872窗口、173.49窗口小时；实测末端而非单纯控制指令。阶段4按域调优，RoboDojo另有内部示范。
- 训练中噪声动作只看过去、当前观测和目标，不看未来视频；未来视频显式读取干净动作；视觉目标仅从初始上下文生成。目标噪声与10%屏蔽提高不完美目标下执行的鲁棒性。
- 真机双臂改用16D关节空间，避免依赖IK在接触附近的不连续；目标每7个16动作块刷新，总112命令约3.73s。VAE增量编码、首步视频MoE预填KV，后9步0.9B BF16动作分支；跳过未来视频去噪但不等于跳过视觉条件。

## 实验与评测对比

| 场景 | 结果 | 条件 |
|---|---|---|
| RoboTwin2.0 | 96.37%（9637/10000） | 50任务，clean 96.68%/随机96.06%，按任务配置推理 |
| RoboDojo | 裸28.53% / guard 31.48% | 54套件2100回合；额外内部示范和评测集设置选择，探索性 |
| 真机堆叠 | 18/20（90%） | Tianji Marvin 30Hz，W4A16 |
| 真机桌面整理 | 16/20（80%） | 四失败均为最后插笔，平均SR85% |

RoboTwin 363失败中151集中于三种紧接触任务。RoboDojo 5历史latent、预测32执行16，25Hz下每0.64s重规划；目标每1.28s刷新，三个guard改动不足26%命令但对任务分别提升30–34百分点，不是无辅助模型能力。真机两项仅40次，PSR97.08%是阶段进度，不是整任务成功率。

## 工程实践：单卡速度不等于控制环频率

| 单5090，10 NFE，16动作/块 | actions/s | 平均ms/块 |
|---|---:|---:|
| 不刷新目标 | 49.95 | 320 |
| 每7块刷新 | 37.76 | 424 |

每块16/30=0.533s消费时间；论文在六段录制轨迹上测得平均吞吐余量，单次目标重算0.52s，仍须验证最坏时延、缓冲和连续miss。报告的25.30GiB峰值显存不适合8GB RTX3070；非路由层、动作头和KV仍BF16。代码与权重未确认公开，不能验证运行时具体实现或重现实机。

## 结论

WAM 并非必须每块生成密集视频。将目标预测、动作和动作条件动态分解，可以让低频目标与较快闭环共存。公开数据支撑预训练和中训练，但本报告并未消融独立的人类视频贡献或证明任意新任务零样本泛化。

## 局限与风险

RoboDojo内部数据与测试设置选择不能公平纳入官方数据榜单；真机试验局限两任务。延迟是录制数据平均量，无p99与周期成功率；紧接触仍是瓶颈。项目页未公开对应权重/代码，非可独立复现的开源模型报告。

## 关联页面

- [动作分块](../methods/action-chunking.md)、[VLA 策略](../methods/vla.md)

- [WAM](../concepts/world-action-models.md)、[Flow Matching](../concepts/flow-matching-embodied-policy.md)
- [Fast-WAM](./paper-fast-wam.md)、[Riemann-1.0](./paper-riemann-1.md)
- [RoboTwin](./robotwin.md)、[RoboDojo](./robodojo.md)
- [WAM 学习路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [论文完整正文与附录](https://arxiv.org/html/2612.48085v1)

## 参考来源

- [论文通读归档](../../sources/papers/weavewam-arxiv-2612-48085.md)
- [项目页归档](../../sources/sites/weavewam-project.md)
