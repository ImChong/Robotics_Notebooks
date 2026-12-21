---
type: entity
project_id: paper-pmm
tags: [paper, repo, humanoid, motion-tracking, world-model, motion-generation]
status: draft
updated: 2026-12-21
arxiv: "2612.26671"
project: https://physicalizing.github.io/
code: https://github.com/physicalizing/PMM
repository_owner: physicalizing
summary: "PMM 把角色执行参考动作的偏差沿着跟踪策略和可微世界模型反传给动作生成器，联合训练生成器与跟踪器。"
original: ../../sources/papers/pmm_arxiv_2612_26671.md
sources:
  - ../../sources/papers/pmm_arxiv_2612_26671.md
related:
  - ./paper-supermimic.md
  - ./paper-dynamimic.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/model-based-rl.md
---

# PMM：通过监督跟踪让生成动作更符合物理 | PMM: Physicalizing the Motion Manifold through Supervised Tracking

## 一句话定义

香港大学 Mingyi Shi、Taku Komura 提出的 PMM 让虚拟角色先试着执行生成动作，再将执行偏差的梯度反馈给动作生成器，而不是让跟踪器在推理时独自补救。

## 英文缩写速查

| 缩写 | 全称 | 本文含义 |
|---|---|---|
| PMM | Physicalizing the Motion Manifold | 利用生成和执行之间的闭环，学习更易执行的运动序列。 |
| DDPM | Denoising Diffusion Probabilistic Model | 平地步态生成器的四步采样方法。 |
| BPTT | Backpropagation Through Time | 在模型预测的多步轨迹上反传跟踪误差。 |
| PD | Proportional–Derivative | 跟踪策略输出的是 PD 目标，不是直接生成电机力矩。 |
| PFNN | Phase-Functioned Neural Network | 论文粗糙地形实验使用的生成器。 |

## 为什么重要

动作看起来像动捕，并不意味着身体做得出来。例如急停时，每一帧姿态可以很自然，但连续几帧要求的动量变化可能超出重力与地面接触所能提供的范围。SuperMimic 路线主要学怎样跟踪既定参考；PMM 接着问：能不能让执行失败改写产生这段参考的模型？

## 核心机制

1. **采样与动力学更新：** MuJoCo Warp 采集角色执行动捕或生成参考的转移，用多步损失拟合下一状态模型 W。平地从头训练，作者使用 4,096 个并行角色、200,000 次迭代；生成参考的部署式采样在第 10,000 次迭代引入，占约四分之一。
2. **更新跟踪器 π：** 固定 W，在 32 步想象轨迹上反传跟踪回报。跟踪器观察近期身体状态和之后十帧参考，输出独立铰链的 PD 目标。
3. **更新动作生成器 G：** 保留动捕去噪监督；固定 π 和 W 的参数，但保留梯度通路。把 G 的输出按 60 Hz 转成参考，在 W 中实际展开 20 步，用生成动作的执行偏差减去同起点动捕的执行偏差，只罚正差。它同时约束「生成动作向做出来的动作靠拢」和「做出来的动作要能继续稳定跟踪」，不是用一串残余力阈值筛样本。四步 DDPM 采样只对最后一步反传；平地使用往返损失，其他任务可另用执行结果对动捕的保真损失。
4. **定义边界：** 文中的物理运动流形是给定身体、起点和解码器下的近似往返不变集合，不是全体物理可行动作。近端映射结论是在固定解码器等假设下对生成器目标最优解的描述，不保证联合训练收敛。

```mermaid
flowchart LR
  Data["动捕与任务条件"] --> G["动作生成器 G"]
  G --> Ref["未来姿态参考"]
  Ref --> Pi["跟踪器 π"]
  Obs["当前身体状态"] --> Pi
  Pi --> W["可微动力学 W"]
  W --> Exec["执行轨迹"]
  Exec --> RT["比较生成参考与执行轨迹，减去动捕误差基线"]
  Ref --> RT
  RT -->|"冻结 π/W 参数，梯度仍通过它们"| G
  Pi --> Sim["MuJoCo Warp 采集转移"]
  Sim -->|"更新动力学"| W
```

## 评测与对比

| 对比条件 | 先生成再跟踪 | PMM | 口径 |
|---|---:|---:|---|
| 平地，生成器和跟踪器一起跑 | 0.132 | 0.009 | MuJoCo 每分钟跌倒；同本体、数据与仿真器；三个训练种子 |
| 粗糙地形测试地图 | 1.59 | 0.61 | 每分钟跌倒，可跌倒后复位；合并两个训练种子 |
| 平地，单独检查运动生成器 | 12.0% | 10.4% | 残余力占体重；对照为独立的直接生成器，不是上一行的跟踪系统 |
| 平地，同一个独立跟踪器 | 1.18 | 1.01 | 每分钟跌倒；只换参考的来源，不换跟踪器 |

均为作者数据。平地闭环虽然更少跌倒、路径误差从 25.4 cm 降到 19.3 cm，脚滑指标却从 29 升到 35 cm/s。替换生成器和跟踪器的消融还显示，联合训练有配对效应：快跑路线在一个训练种子中，用 PMM 跟踪器换接直接生成器时，64 个角色至少 60 个跌倒。不要将整套系统的收益归到生成器或跟踪器一侧。

## 结论

把跟踪偏差反馈给动作生成器后，联合系统在论文的步态仿真中跌倒更少，平地脚滑速度同时增加。

- 对比步态时固定本体、路线和仿真器，同时记录跌倒次数、路径误差与脚滑速度。
- 用同一跟踪器比较不同生成器的参考动作，再交换组件检查收益对联合训练搭配的依赖。
- 用公开的平地实现复跑对照。粗糙地形和真机部署需要各自的验证。

## 工程实践

- **从公开平地路线做对照。** 作者只发布交互步态实现：Linux/CUDA 训练和评测，离线 ONNX 演示可仅用 CPU。首轮可让三种模式接收同一条 `inference/routes/fast.npz`，并分别记录跌倒、轨迹和耗时；NPZ 是 60 Hz 结果，BVH 可用于动画预览。先运行现有检查点，不必重训。
- **区分三个时间量。** 平地模型读取最近 10 个 30 fps 运动帧，生成未来 45 帧（1.5 秒），不是每 1.5 秒才规划一次。默认每 0.1 秒重规划；插值和差分产生 60 Hz 跟踪参考，跟踪器以 60 Hz 更新 PD 目标。仿真子步和硬件电机频率不由这两个频率推出。
- **区分 CPU 演示和训练资源。** 作者的 M3 Max（较早同架构检查点）每个 60 Hz 步平均约 4.2 ms（仅 G）、6.5 ms（G+π+W）或 5.1 ms（G+π+MuJoCo）。这不是 G 每次采样的延迟，也不是 RTX 3070 数据。作者报告 4090 平地训练 43.4 GPU 小时，仓库估计训练约需 13 GB 显存；8 GB 显卡先选 CPU 推理，不假定能直接训练。
- **数据与评测制品。** 作者 README 标明 G 使用 LAFAN1-resolved 的 12 个片段、约 43 分钟；π、W 接触数据准备脚本的更广片段集。离线用仓库内 ONNX；评测下载 `pmm_seed0.pt` 与独立跟踪器 `tracker_ind.pt`。README 单种子完整系统表为 0.016 次/分钟，不是论文三种子均值 0.009。代码 MIT，不外推到上游动捕、角色资产或权重。未下载权重或运行。

### 源码运行时序图

静态核对：[离线入口](https://github.com/physicalizing/PMM/blob/ca151a70456788d8e76bd72e29ecd202d8f91d90/inference/run.py)、[会话](https://github.com/physicalizing/PMM/blob/ca151a70456788d8e76bd72e29ecd202d8f91d90/inference/pmm_infer/session.py)、[ONNX 加载](https://github.com/physicalizing/PMM/blob/ca151a70456788d8e76bd72e29ecd202d8f91d90/inference/pmm_infer/models.py)。

```mermaid
sequenceDiagram
  participant CLI as inference/run.py
  participant S as Session.tick
  participant G as 动作生成器 ONNX
  participant P as 跟踪器 ONNX
  participant B as 学习动力学或 MuJoCo
  CLI->>CLI: 读取路线或摇杆事件，加载对应模型
  loop 每个 60 Hz 步
    CLI->>S: 输入命令
    opt 到重规划边界，默认每 6 个控制步
      S->>G: 最近轨迹历史与当前路径条件
      G-->>S: 新的运动计划
    end
    alt wm 或 mujoco
      S->>P: 身体状态和插值后的参考
      P->>B: 关节 PD 目标
      B-->>S: 下一身体状态
    else kinematic
      S->>S: 直接推进运动学计划
    end
  end
  CLI->>CLI: 保存 NPZ，并按需导出 BVH
```

## 局限

- 是虚拟角色和仿真实验，不是 Unitree G1 真机策略；论文没有验证抓取、物体接触，也没有现成的迁移或部署结果。
- 更容易执行不等于更自然或更准确：精确关键帧、表现力和动力学有冲突；学习动力学对接触也存在误差。粗糙地形、语音手势、音乐舞蹈、插帧和游泳的实现仍列为待发布。
- 已读官方 HTML 的完整正文 §1–8、图表和参考文献。正文另引用证明、观测与评测定义等补充材料，未找到该附件，不能说补充材料已通读。

## 关联页面

- [SuperMimic](./paper-supermimic.md)：在可微世界模型中优化人形参考跟踪，对照 PMM 多出的生成器梯度。
- [DynaMimic](./paper-dynamimic.md)：以显式刚体动力学和接触预测改进跟踪，区分状态更新机制。
- [动作重定向流程](../methods/robot-motion-retargeting-workflow.md)：把角色生成和目标机器人可执行检查分开验收。
- [基于模型的强化学习](../methods/model-based-rl.md)：对照学习动力学的用法；PMM 的跟踪更新走可微回报反传，不是 PPO。

## 参考来源

- [官方 arXiv v1 正文](https://arxiv.org/html/2612.26671v1) · [论文条目](https://arxiv.org/abs/2612.26671v1)。
- [作者项目主页](https://physicalizing.github.io/) · [作者 GitHub](https://github.com/physicalizing/PMM) · [作者交互演示](https://anonymous5u439-pmm-demo.static.hf.space/loco/index.html)。
- [原文与源码核对记录](../../sources/papers/pmm_arxiv_2612_26671.md)。

## 推荐继续阅读

- 对照论文 §4.4 与 §6.4：同一个世界模型既训练跟踪器，也把身体的响应传给参考生成器；交换生成器和跟踪器验证收益是否依赖两者配对。
