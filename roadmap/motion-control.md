# 主路线：运动控制 → 物理智能全栈成长路线

**首屏导读**：

- **为谁**：想做人形 / 双足运动控制，并想一路看懂 Physical AI（VLA、世界模型、部署）的算法工程师。
- **一句话**：从传统控制或强化学习起步，让机器人**稳稳站住、走起来**，再验证部署、比较两种方法，接入指令与操作。
- **每层怎么学**　先按[四种条件](#equipment-start)选第一项实验，沿[模块表](#module-map)补先修，再去[纵深目录](#depth-optional-index)解决具体问题。

**摘要**：

- **一条主线**：L−1 到 L7 讲人形 / 双足运动控制，L8 到 L11 扩展到具身模型。核对观测和反馈后，可带一条闭环基线做 L6 与 L12 的部署验证。
- **打底与传统控制**：L−1 ~ L3 打底（全景、数学、运动学、动力学、控制基础），L4 讲 LIP/ZMP、MPC、TSID/WBC。
- **学习与落地**：L5 讲 RL / IL / 动作重定向，L6 ~ L7 讲 Sim2Real 与全栈出口。
- **向上扩展**：L8 ~ L12 覆盖 Transformer、Diffusion / Flow Matching、VLA、世界模型、ONNX / ROS2 部署。

<a id="project-video"></a>

<figure class="roadmap-video">
<video controls preload="none" playsinline poster="assets/video/roadmap-project-guide.jpg" aria-label="项目导读，停得很准为什么没通过">
<source src="assets/video/roadmap-project-guide.mp4" type="video/mp4">
<a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4">播放项目导读</a>
</video>
<figcaption><strong>项目导读</strong>（2:50 · 7 章 · 中文合成配音与字幕）　跟着一次失败选起点，再做同条件对照。<a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4">打开视频</a> · <a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.vtt" download>中文字幕</a> · <a href="https://github.com/ImChong/Robotics_Notebooks/tree/main/media/roadmap-motion-control-video/project">讲稿与脚本</a></figcaption>
<details class="roadmap-video-chapters">
<summary>按项目问题跳转</summary>
<ol>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=0.00">00:00 看懂一次失败</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=21.92">00:21 复跑旧观测</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=45.48">00:45 按设备选起点</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=70.08">01:10 从一条分支到两条</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=93.80">01:33 把对照做公平</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=117.32">01:57 让任务真正结束</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-project-guide.mp4#t=142.32">02:22 从纵深返回主线</a></li>
</ol>
</details>
</figure>

<details class="roadmap-video-archive">
<summary>回看原版逐级讲解（1:39:40 · 24 章）</summary>
<a id="roadmap-video"></a>
<figure class="roadmap-video">
<video controls preload="none" playsinline poster="assets/video/roadmap-motion-control-explained-poster.jpg" aria-label="原版逐级讲解，运动控制与物理智能">
<source src="assets/video/roadmap-motion-control-explained.mp4" type="video/mp4">
当前浏览器无法内嵌播放，可<a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4">直接打开视频文件</a>。
</video>
<figcaption><strong>原版逐级讲解</strong>（1:39:40 · 24 章 · 中文配音与字幕）　按 L−1 到 L12 回看原理与自测。选课与验收请以当前模块表为准。<a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4">新标签页打开 / 下载</a> · <a href="https://github.com/ImChong/Robotics_Notebooks/tree/main/media/roadmap-motion-control-video">讲解稿与生成脚本</a></figcaption>
<div class="roadmap-video-chapters">
<strong>原版章节时间点</strong>
<ol>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=0.00">00:00 开场：这条路线要回答什么</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=110.52">01:50 全景地图：从 camera image 到 motor torque</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=350.28">05:50 L−1 序言：机器人技术栈全景</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=545.00">09:05 L0 数学与编程基础</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=774.44">12:54 L1 机器人学骨架：FK / IK / Jacobian</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=1053.08">17:33 L2 动力学与刚体建模</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=1323.00">22:03 L3 控制基础与最优化</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=1738.72">28:58 L4 人形运动控制主干：方法链总览</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=1952.84">32:32 L4.1 LIP / ZMP：会走路的倒立摆</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=2258.08">37:38 L4.2 质心动力学 Centroidal Dynamics</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=2431.44">40:31 L4.3 轨迹优化与 MPC</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=2641.16">44:01 L4.4 TSID / 全身控制 WBC</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=2835.92">47:15 L5 强化学习基础：MDP → PPO</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=3254.12">54:14 L5.2 RL 在人形运动控制里的应用</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=3499.76">58:19 L5.3 模仿学习：BC · DAgger · DeepMimic · AMP</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=3734.56">1:02:14 L5.4 动作重定向</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=3991.16">1:06:31 L6 综合实战：Sim2Real</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=4284.00">1:11:24 L7 出口：从运动控制看整个技术栈</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=4530.00">1:15:30 L8 Transformer 与表征：从 token 到 VLM</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=4748.52">1:19:08 L9 动作生成：Action Chunk · Diffusion · Flow Matching · DiT</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=5017.00">1:23:37 L10 VLA / 基础策略：π 系列与 GR00T</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=5284.00">1:28:04 L11 世界模型与 Physical AI 平台</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=5501.76">1:31:41 L12 部署：从训练好的策略到真机电机</a></li>
<li><a href="https://imchong.github.io/Robotics_Notebooks/assets/video/roadmap-motion-control-explained.mp4#t=5748.92">1:35:48 收尾：过滤新工作 · 纵深方向 · 常见卡点 · 全路线回顾</a></li>
</ol>
</div>
</figure>
</details>

## 三句话先懂这条路线

1. **先做一个能复跑的项目。** 理解关节反馈后，传统控制和强化学习任选一路起步。
2. **用相同的任务比较两条路线。** 保留模型、指令、观测和失败回放，找出哪一步开始偏离预期。
3. **按设备条件验收。** 只有电脑也能做完仿真闭环。台架和整机的表现分别用实测记录说明。

> **本路线要回答的终极问题**：一个 Physical AI 系统，从 camera image 到 robot motor torque，中间到底经过了哪些模块？答案见 [Physical AI 全栈视图](#physical-ai-full-stack-view)，逐层展开在 L0–L12。

<a id="roadmap-nav-start"></a>

## 先看哪里（导航）

- 想 **先看视频**，用[项目导读](#project-video)跟一次失败回放，或看[原版逐级讲解](#roadmap-video)（1:39:40，24 章）。
- 想 **30 秒先理解整个机器人技术栈**：跳到 [L−1 序言](#l1-序言机器人技术栈全景--怎么读这条路线)。
- 想 **最短可执行路径**：跳到 [最小可执行学习路径（90 天版本）](#project-90-days)。
- 想 **今天就做一次实验**，按[四种现有条件](#equipment-start)选起点。遇到瓶颈可以选一条纵深，读完后[带着结果回到主线](#return-work)。
- 想 **按项目选课**，先选[三种入口](#module-entry)，再查[模块与章节对照](#module-map)和[五级验收](#practice-evidence)。跟视频学习时仍可按 L−1 到 L12 查章节。
- 想 **先看 Physical AI 全栈地图 / 时间有限只走核心路径**：跳到 [Physical AI 全栈视图](#physical-ai-full-stack-view) 与 [Physical AI Core Path](#physical-ai-core-path)。
- 看到 **新模型 / 新论文不知道要不要学**：先用 [How to filter new Physical AI work](#physical-ai-signal-vs-noise) 过一遍。
- 想 **直接走某个方向**：跳到 [可选纵深](#depth-optional-index)，三十八条独立路线页各自标了适合谁、从主线哪一层衔接。

---

## Physical AI 全栈视图：从 camera image 到 motor torque

<a id="physical-ai-full-stack-view"></a>

**这一节是整条路线的"地图页"。** 本路线以 **Robot Control + Robot Learning + Sim2Real** 为纵向主干（L0–L6），再向上扩展到 **Transformer → 动作生成 → VLA → World Model**（L8–L11），向下落到 **真机部署**（L12）。先做运控部署的读者可从 L6 直接进入 L12。

### 8 层 + 部署：与本路线章节的对应

| 层 | 这一层要回答什么 | 本路线章节 | 关键节点 |
|----|----------------|-----------|---------|
| **① Robot Fundamentals** | 机器人为什么会动？神经网络最终控制的对象是什么？ | [L0](#l0-数学与编程基础)–[L2](#l2-动力学与刚体建模) | 坐标系 · SO(3) / SE(3) · FK / IK · Jacobian · 刚体 / 接触动力学 · 摩擦 · 执行器 · 状态估计 |
| **② Robot Control** | policy 输出之后，谁把它变成力矩？ | [L3](#l3-控制基础与最优化)–[L4](#l4-人形运动控制主干) | PID / PD · 位置 / 速度 / 力矩控制 · 阻抗 · MIT-style PD · WBC · QP · MPC |
| **③ Robot Learning** | 策略怎么从数据 / 试错里学出来？ | [L5](#l5-强化学习与模仿学习) | MDP → Value → Policy Gradient → Actor-Critic → GAE → PPO；BC · DAgger · DeepMimic · AMP · BeyondMimic · MimicKit |
| **④ Sim2Real** | 仿真里好的策略，为什么真机上会失败？ | [L6](#l6-综合实战) | DR · 观测噪声 · 延迟 · 执行器建模 · SysID · Teacher-Student · Sim2Sim |
| **⑤ Transformer / Representation** | 图像、语言、机器人状态怎么变成同一种"token"？ | [L8](#physical-ai-l8-transformer) | token · embedding · QKV · self / cross-attention · ViT · VLM |
| **⑥ Action Generation** | 为什么现代策略一次输出一段动作，而不是一个动作？ | [L9](#physical-ai-l9-action-generation) | Action Chunk · Diffusion Policy · Flow Matching · DiT · Action Expert |
| **⑦ VLA / Foundation Policy** | 一个模型怎么同时"看懂、听懂、动起来"？ | [L10](#physical-ai-l10-vla) | π0 → π0.5 → 后续 π 模型 · GR00T N1（System 2 / System 1） |
| **⑧ World Model + Physical AI Platform** | 数据不够、真机太贵时，拿什么训练和评测？ | [L11](#physical-ai-l11-world-model) | World Foundation Model · Cosmos · Isaac Sim / Isaac Lab · 合成数据 |
| **Deployment → Real Robot** | 训练好的网络怎么在真机上按时跑起来？ | [L12](#physical-ai-l12-deployment)（系统背景见 [L7.4](#l7-4-system-stack)） | ONNX · TensorRT · ROS2 · ros2_control · Jetson · PREEMPT_RT · CAN / EtherCAT |

### 主干与分支（不是单链）

```mermaid
flowchart TB
  P["① Robot Physics<br/>FK / IK · Jacobian · Dynamics<br/>L0–L2"]
  C["② 反馈基础<br/>PD · Impedance · L3"]
  MC["模型控制<br/>MPC · WBC · L4"]
  RL["③ RL<br/>MDP → Actor-Critic → PPO<br/>L5.1–L5.2"]
  IL["③ IL / Motion Imitation<br/>BC · DAgger · DeepMimic · AMP<br/>L5.3–L5.4"]
  S2R["④ 迁移验证<br/>观测 · 时序 · 执行器 · L6"]
  TF["⑤ Transformer / VLM<br/>token · QKV · ViT<br/>L8"]
  GEN["⑥ Action Generation<br/>Diffusion · Flow Matching · DiT<br/>→ Action Chunk · L9"]
  VLA["⑦ VLA / Foundation Policy<br/>π0 · GR00T<br/>L10"]
  WM["⑧ World Model<br/>Cosmos<br/>L11"]
  SIM["Simulation / Data<br/>Isaac Sim · Isaac Lab<br/>L11"]
  DEP["部署验证<br/>控制器或策略 · L12"]
  HW["Real Robot<br/>CAN / EtherCAT · Motor<br/>L12"]

  P --> C
  C --> MC --> S2R
  C --> RL --> S2R
  C --> IL --> S2R
  S2R --> DEP
  DEP -. "通过保护与接管验证后选做" .-> HW
  IL --> TF --> GEN --> VLA
  IL -. "BC 基线" .-> GEN
  VLA -. "动作执行" .-> DEP
  VLA -. "预测与规划" .-> WM --> SIM

  classDef trunk fill:#142a3a,stroke:#00d4ff,stroke-width:2px,color:#fff
  classDef ext fill:#0d4f5c,stroke:#00d4ff,stroke-width:2px,color:#fff
  classDef hw fill:#1a1a1a,stroke:#888,color:#ddd
  class P,C,MC,RL,IL,S2R trunk
  class TF,GEN,VLA,WM,SIM ext
  class DEP,HW hw
```

图中实线给出常用读法，虚线表示按任务选用的连接。选择控制分支时可先做一条。部署要核对估计与反馈，完整结业要比较两条分支，具体先修见[模块对照](#module-map)。

- **Simulation → RL**：L11 的仿真平台同样是 L5 RL 训练的场地。
- **Sim2Real → Deployment**　传统控制器与 RL 策略都可以从 L6 直接进入 L12。
- **Control → Real Robot**：无论上层是 PPO 还是 VLA，低层 PD / WBC 始终在环（见 [L3](#policy-vs-low-level-controller)）。
- **Real Robot → Sim2Real**：真机失败回到 [L6 失败来源表](#l6-sim2real-chain) 复盘。

### 一个 Physical AI 系统：从 camera image 到 motor torque

```mermaid
flowchart TB
  Img["Camera image"] --> VT["Patch → visual token"]
  Lang["Language instruction"] --> TT["Text token"]
  St["Robot state<br/>q · q̇ · IMU"] --> SE["State embedding"]
  VT --> VLM["VLM · System 2<br/>语义理解 / 任务推理"]
  TT --> VLM
  VLM --> AE["Action Expert · System 1<br/>Flow Matching / Diffusion · DiT"]
  SE --> AE
  AE --> AC["Action chunk<br/>a_t … a_t+H"]
  AC --> LL["低层策略 / WBC<br/>RL tracking policy 或 QP"]
  LL --> QT["q_target / τ_ff"]
  QT --> PD["PD / 阻抗（常在驱动器内）<br/>τ = Kp(q_des − q) + Kd(q̇_des − q̇)"]
  PD --> BUS["CAN / EtherCAT"]
  BUS --> M["电机电流环 → torque"]
```

电机编码器与 IMU 的读数再作为下一拍的 Robot state 反馈回来，形成闭环。

| 环节 | 典型频率量级（因平台而异） | 在本路线哪一层 |
|------|--------------------------|--------------|
| VLM 语义理解（System 2） | 较慢；与动作头解耦运行 | L8 / L10 |
| 动作头出 action chunk（System 1） | 端到端网络常 10–50 Hz；GR00T N1 报告约 120 Hz 出 chunk、π0 约 50 Hz 控制 | L9 / L10 |
| 低层 tracking policy / WBC | 学习型跟踪器如 SONIC 约 50 Hz；模型式 WBC 常为数百 Hz 至 1 kHz，按平台实测 | L4.4 / L5.2 |
| 关节 PD / 电流环 | 驱动器内更高频闭环 | L3 / L12 |

> 频率数字来自站内已有页面：[控制与推理频率解耦](../wiki/concepts/control-inference-frequency-decoupling.md)、[GR00T N1](../wiki/entities/paper-hrl-stack-34-gr00t-n1.md)、[π0](../wiki/entities/paper-pi0.md)、[SONIC 部署栈](../wiki/entities/nvidia-sonic.md)。**网络查询、动作下发、跟踪控制与驱动器内环是不同频率**；要分别核对，不能把某一架构的 1 kHz 当成所有学习型跟踪器的门槛。

<a id="physical-ai-core-path"></a>

### Physical AI Core Path（时间有限时的最短路径）

先学 [L1 运动学](#l1-机器人学骨架)、[L2 动力学与观测](#l2-动力学与刚体建模)和 [L3 关节反馈](#policy-vs-low-level-controller)，再按第一个项目选择入口。

| 已有能力或目标 | 下一步 | 带到 [L6](#l6-综合实战) 的结果 |
|---|---|---|
| 用模型控制站立 | [L4](#l4-人形运动控制主干) 的 LIP/ZMP、质心规划与全身控制 | 可重复的站立或迈步轨迹、接触约束与跟踪误差 |
| 用强化学习走路 | [M06 训练与数据切分](#module-m06) → [L5.1](#l5-1-rl-basics) 的 MDP、Actor-Critic、[PPO](../wiki/methods/ppo.md) → [L5.2](#l5-2-rl-locomotion) | 可回放的速度指令、策略和观测定义。跟踪示范时再学 [DeepMimic / AMP](#l5-3-imitation-learning) |
| 已有控制器或训练好的策略 | 先复跑原任务，核对模型、单位、控制周期和动作限制 | 基线配置、可用传感量和失败判据。标明复用了哪些实现 |

完成 [L6 的仿真回归](#l6-sim2real-chain) 后就可以做 [L12 部署验证](#physical-ai-l12-deployment)。要让机器人按指令抓取，先补 [M06 深度学习基础](../wiki/concepts/deep-learning-foundations.md)和 [M09 视觉与操作](#module-m09)，再学 [L8 注意力](#physical-ai-l8-transformer) → [L9 扩散与流匹配](#physical-ai-l9-action-generation) → [L10 VLA](#physical-ai-l10-vla)。比较动作后果可并行读 [L11 世界模型](#physical-ai-l11-world-model)。

<a id="physical-ai-signal-vs-noise"></a>

### How to filter new Physical AI work（Signal vs Noise）

看到一个新模型 / 新论文，先问：

1. 它改变了 Physical AI pipeline 的**哪个模块**（上面 8 层 + 部署中的哪一格）？
2. 是**新的机制**，还是只是新的 model name？
3. 是否**跨机器人 / 跨任务**有效？
4. 是否有 **paper / code / benchmark**？
5. **6–12 个月之后**这个概念是否仍然值得知道？

> **If you cannot place a new work into the roadmap, do not learn it deeply yet.**

**资料选择原则**：每个关键概念最多推荐 **1 个 canonical paper + 1 个官方 project page + 1 个 GitHub + 可选 Hugging Face**，没有对应链接就跳过；优先官方来源，不收二手博客 / 聚合站。L8–L12 的"推荐读什么"都按这个规则写。

---

<a id="l1-序言机器人技术栈全景--怎么读这条路线"></a>

## L−1 序言：机器人技术栈全景 & 怎么读这条路线

**这一节是给完全没看过机器人的读者准备的"软着陆台阶"。** 资深读者可以直接跳到 [L0 数学与编程基础](#l0-数学与编程基础) 或 [最小可执行学习路径](#project-90-days)。

<a id="30-秒看懂一台机器人在干嘛"></a>

### 30 秒看懂"一台机器人在干嘛"

把任何机器人——扫地机、机械臂、自动驾驶、人形——拆开看，都在循环跑同一个 4 步：

```mermaid
flowchart LR
  Sensor["感知 (Sensor)<br/>摄像头 · IMU · 编码器<br/>力觉 · 雷达"]
  Plan["决策 / 规划 (Plan)<br/>任务规划 · 运动规划<br/>SLAM"]
  Control["控制 (Control)<br/>把规划翻译成关节指令<br/>★ 本路线主战场 ★"]
  Body["执行 (Actuator · Body)<br/>电机 · 减速器 · 关节<br/>本体结构"]

  Sensor --> Plan --> Control --> Body
  Body -. 反馈 .-> Sensor

  classDef mainFocus fill:#0d4f5c,stroke:#00d4ff,stroke-width:3px,color:#fff
  classDef other fill:#1a1a1a,stroke:#444,color:#ddd
  class Control mainFocus
  class Sensor,Plan,Body other
```

- **感知**：摄像头 / IMU / 编码器 / 力觉 / 雷达 → 让机器人知道"自己在哪、世界长什么样"。
- **决策 / 规划**：高层任务规划、运动规划、SLAM → 决定"要去哪、走哪条路"。
- **控制**：把规划目标变成关节级指令 → 决定"每个关节这一毫秒该出多少力 / 转多少角度"。
- **执行**：电机、减速器、关节、本体结构 → 把指令变成机械运动。

> **先从控制入手。** 在 [L7 出口层](#l7-system-overview) 了解其余环节，做全栈项目时再沿 [M09–M12](#module-m09) 把感知、规划、操作和任务核验串起来。

### 为什么以"人形 / 双足"为主载体

人形机器人通常有很多关节，躯干没有固定在地面上（**浮动基**）。迈步时，支撑会从双脚切换到单脚，再回到双脚。
这样可以用同一个任务观察平衡、关节反馈和接触约束怎样互相影响。迁移到机械臂、四足或轮式底盘时，要重新核对驱动和接触条件。

### 三种读者的不同读法

| 你是谁 | 推荐读法 | 不需要做什么 |
|--------|---------|------------|
| **完全外行**（想搞懂术语，能和工程师对话）| 只读每一 L 的"场景隐喻 / 学完能做什么 / 推荐读什么"和各层「英文缩写速查」 | 不需要写一行代码、不需要做练习 |
| **想入行**（程序员 / 在校生）| 跟 [最小可执行 90 天路径](#project-90-days) → 按[模块对照](#module-map)补缺项，最后做全栈项目 | 不需要先读完所有论文 |
| **资深从业者**（有相关经验、查漏补缺）| 直接跳 L4 / L5，重点看每层的"常见误区 / 自测题"；用 [可选纵深](#depth-optional-index) 切入研究方向 | 不需要重读 L0–L2 基础 |

### 怎么用每一层

每一个 L（除 L−1 / L7 外）都遵循同一套格式：

1. **场景隐喻** — 一句话比喻，给完全外行用
2. **为什么存在 / 上一层的局限** — 解释要解决的困难和适用条件
3. **前置知识 → 核心问题 → 推荐做什么 → 推荐读什么 → 学完输出什么** — 工程化执行清单
4. **常见误区 + 自测题** — 给资深读者快速校准

文中的「动手试一试」选自 [Oleg Shipitko 的交互课程](../wiki/entities/course-shipitko-modern-robotics-physical-ai.md)。这些选做实验可以直接在浏览器里做，链接中的数字是英文课号。部分实验要按提示逐步解锁操作。先猜结果，再动手，记下哪次变化出乎意料。课内用的是简化场景，真机表现还要单独验证。

> **动手试一试 · [0.1 换了灯光，还能找到杯子吗？](https://modernrobotics.ru/en/lessons/0-1-dve-paradigmy.html#lab1)**
>
> 让三只机械臂同时伸手去够杯子。一只按规则做，一只从示范中学，另一只用学到的方法找杯子、按规则规划路线。点 `Run`，先看换灯光的场景，再看有障碍物的场景。失败时，是没认出杯子，还是没绕开障碍物？

### 资深读者 skip-to 矩阵

如果你已经在工作中接触过机器人控制，根据你能回答出的问题，可以直接跳到对应 L。**点击下面的按钮直达对应章节：**

<div class="skip-to-buttons" style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; margin:18px 0;">
<a class="btn-secondary" href="#l1-机器人学骨架" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>我会 NumPy，不懂 SE(3)</strong><span style="opacity:0.7; font-size:0.85em;">→ L1 机器人学骨架</span></a>
<a class="btn-secondary" href="#l2-动力学与刚体建模" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>会 Pinocchio FK / Jacobian，不熟 RNEA / CRBA / ABA</strong><span style="opacity:0.7; font-size:0.85em;">→ L2 动力学与刚体建模</span></a>
<a class="btn-secondary" href="#l4-人形运动控制主干" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>会固定基逆动力学，浮动基没碰过</strong><span style="opacity:0.7; font-size:0.85em;">→ L4 人形运动控制主干</span></a>
<a class="btn-secondary" href="#l41-lip--zmp" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>熟 LQR / MPC，没系统学 LIP / Centroidal / WBC</strong><span style="opacity:0.7; font-size:0.85em;">→ L4.1 LIP / ZMP</span></a>
<a class="btn-secondary" href="#l5-2-rl-locomotion" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>会 IsaacLab PPO，不知如何和传统控制结合</strong><span style="opacity:0.7; font-size:0.85em;">→ L5.2 RL 在人形运动控制里的应用</span></a>
<a class="btn-secondary" href="#l6-综合实战" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>跑通仿真 RL，没做过 sim2real 部署</strong><span style="opacity:0.7; font-size:0.85em;">→ L6 综合实战</span></a>
<a class="btn-secondary" href="#l7-system-overview" style="flex-direction:column; padding:14px 18px; text-align:center; border-radius:14px; line-height:1.5;"><strong>做过运动控制，想看当下机器人 AI 全景</strong><span style="opacity:0.7; font-size:0.85em;">→ L7 出口与前沿地图</span></a>
</div>

**决定先走哪条路时，先看你手上有什么。** 有动力学模型和接触约束，可以先做 L4。有可复跑的训练环境，可以先做 L5.1–5.2。两边共用 L3 的关节反馈和 L6 的部署检查。做混合控制时，再说明策略给 WBC 的是参考目标、残差还是控制参数。

### 英文缩写速查（L−1 全路线鸟瞰）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DOF | Degrees of Freedom | 机器人能独立运动的方向数；人形常见约 25 DOF。 |
| FK | Forward Kinematics | 关节角 → 末端位姿。 |
| IK | Inverse Kinematics | 末端目标 → 反推关节角。 |
| CoM | Center of Mass | 整机质心；平衡控制的核心状态之一。 |
| ZMP | Zero Moment Point | 接触面内合力矩为零的点；留在支撑多边形内则不易翻倒。 |
| DCM | Divergent Component of Motion | 发散运动分量；用于落点与平衡前瞻。 |
| CP | Capture Point | 踩下即可渐近停稳的落点；常由 DCM 导出。 |
| MPC | Model Predictive Control | 滚动时域内在线求解最优控制。 |
| WBC | Whole-Body Control | 全身多任务力矩分配与约束处理。 |
| TSID | Task-Space Inverse Dynamics | 任务空间逆动力学；WBC 常用实现框架。 |
| PID | Proportional–Integral–Derivative | 经典反馈控制；单关节保底常用。 |
| LQR | Linear Quadratic Regulator | 线性二次最优调节器；平衡 baseline。 |
| RL | Reinforcement Learning | 试错学习策略。 |
| PPO | Proximal Policy Optimization | 常用 on-policy RL 算法。 |
| IL | Imitation Learning | 从示范数据学策略。 |
| BC | Behavior Cloning | 监督模仿；IL 的最简形式。 |
| Sim2Real | Simulation to Reality | 仿真策略迁移真机。 |
| DR | Domain Randomization | 仿真随机化参数以提升真机鲁棒性。 |
| URDF | Unified Robot Description Format | 机器人连杆与关节的 XML 描述格式。 |
| MJCF | MuJoCo XML Format | MuJoCo 仿真用的模型描述格式。 |
| IMU | Inertial Measurement Unit | 惯性测量单元（加速度计 + 陀螺仪等）。 |
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图。 |
| VLA | Vision–Language–Action | 视觉–语言–动作一体大模型路线。 |
| ROS | Robot Operating System | 机器人中间件与通信生态（ROS2 为新一代）。 |

> 各 L 层正文前还有**该层专用**缩写表；外行先扫本表建立「听到能对上号」的肌肉记忆即可。

<a id="一本贯穿全程的教材modern-robotics"></a>

### 一本贯穿全程的教材：Modern Robotics

[Modern Robotics（Lynch & Park）](../wiki/entities/modern-robotics-book.md) 是本路线 L0–L4 的"语法书"。**它不教人形 locomotion，但它把'位姿 / 速度 / 力 / 动力学'用统一的 twist / screw / wrench 语言讲清楚了。** 后面每一层下面的"推荐读什么"里会指给你具体章节，这里先说一遍它在全程的位置，避免每一层重复引用：

| Modern Robotics 章节 | 接到本路线哪一层 |
|--------------------|----------------|
| Ch 2–3：Configuration Space / Rigid-Body Motions | L0–L1（SE(3) 字母表） |
| Ch 4–6：Forward / Velocity / Inverse Kinematics | L1 |
| Ch 5、Ch 8：Statics / Dynamics of Open Chains | L2 |
| Ch 9：Trajectory Generation | L3 / L4.3 |
| Ch 11：Robot Control | L3 / L4.4 |

> Ch 7 是 **Kinematics of Closed Chains（闭链运动学）**，Ch 10 是 **Motion Planning**，可按任务选读；力控见 **Ch 11.5 Force Control / Ch 11.6 Hybrid Motion-Force Control**，与 L3 / L4.4 衔接。

**官方资源**：[项目页](https://modernrobotics.northwestern.edu/) · [书 PDF 与视频（Northwestern wiki）](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) · [配套代码 NxRLab/ModernRobotics](https://github.com/NxRLab/ModernRobotics)。**不要求读完整本书**——对 Physical AI 路线，重点吃透 **SE(3)、FK / IK、Jacobian、Dynamics** 四块（上表 Ch 2–6、Ch 8）即可。

---

<a id="最小可执行学习路径90-天版本"></a>

## 最小可执行学习路径（90 天版本）

<a id="project-90-days"></a>

90 天的目标是交付**一个能重复运行、能解释失败的运控项目**。用现成模型起步，按基础和算力调整节奏。首次运行只需要 CPU 和 Python，在仓库根目录执行 `python3 examples/roadmap/run.py`，对照[共用样例说明](../examples/roadmap/README.md)找出一次失败和一次复测。

| 时间 | 动手任务 | 本段完成的标志 |
|---|---|---|
| 第 1–10 天 | [M00](#module-m00) 固定环境，做 [M01](#module-m01) 坐标往返 | 同一配置可复跑，能识别坐标方向或单位错误 |
| 第 11–23 天 | 用 [M02](#module-m02) 核对 [Locomotion](../wiki/tasks/locomotion.md) 模型 | 交关节映射、雅可比差分和重力矩对照，定位仿真中的关节错序 |
| 第 24–38 天 | 在 [M03](#module-m03) 做[观测对照](#observation-replay)，在 [M04](#module-m04) 做关节 PD 或倒立摆 [LQR](../wiki/formalizations/lqr.md) | 分开改变采样与偏置，区分估计偏差和控制失稳 |
| 第 39–60 天 | 在[两条运控分支](#physical-ai-core-path)中选一条，做 M05 站立与单步，或 M06 行为克隆后接 M07 平地速度跟踪 | 交一条闭环基线，说明哪些部分自己训练或实现、哪些复用已有实现 |
| 第 61–74 天 | 在双方都支持的任务上做同条件对照。只有一个实现时先做单变量扰动测试 | 固定初态、指令、观测权限与周期，报告跟踪误差和失稳次数，保留中止回合 |
| 第 75–85 天 | 做 [M08](#module-m08) 的 [L6 迁移回归](#l6-sim2real-chain)与 [L12 计时](#physical-ai-l12-deployment) | 正常、超时和观测异常分别记录，标明测量边界 |
| 第 86–90 天 | 在新环境独立复跑，按[五级验收](#practice-evidence)写报告 | 提交命令、版本、结果表、一次失败的修复前后记录和未实测项 |

<a id="equipment-start"></a>

### 按现有条件选第一次实验

先看手上有什么，做一次能验收的实验。再用[三种学习入口](#module-entry)判断还要补哪些模块。

**只有 CPU**　从 [M00](#module-m00) 开始，用 Python 3.10+ 运行[平面步行样例](../examples/roadmap/README.md)。按下方命令重放种子 10 的旧观测。

交付　T2 记录复跑命令与首个错误时刻。接着做 [M04](#module-m04) 与 [M05](#module-m05)，自己跑过闭环扰动和修复对照后，按 T3 报告模型内的结果。

**已有策略**　先查动作顺序、单位、归一化与限幅。冻结权重，复跑 [M07](#module-m07) 的固定速度指令。没有自己的权重时可用 [PPO 样例](depth-rl-locomotion.md#lab-d15)。

交付　T2 记录输入与输出往返测试。T3 另交仿真跟踪误差和中止记录。核对 [M03](#module-m03) 与 [M04](#module-m04) 后进 [M08](#module-m08)，独立训练能力另验。

**已有控制器**　在 [M04](#module-m04) 记录请求值和实际执行值。从相同初态注入同一扰动，在仿真里对比启用限幅与关闭限幅的结果。

交付　T3 记录恢复时间、峰值和未恢复回合。带上 [M03](#module-m03) 的观测记录直达 [M08](#module-m08)，不要求先训练策略。

**可用实机**　先做 [M08](#module-m08) 的离线回放与仿真回归，再按[部署验证](depth-sim2real.md#lab-d23)核对隔离、急停、授权与接管。保护条件未经验证就停在仿真。

交付　T4 分开交目标板时延、部件台架响应和整机任务表现。板上准时不能证明关节达标，台架通过也不能证明整机稳定。未测项留空，注明原因。

**一次复跑**　在仓库根目录执行以下命令。输出写入单独的 `runs/roadmap/first` 目录，重复运行会覆盖同名结果。

```bash
python3 examples/roadmap/run.py --out runs/roadmap/first
python3 examples/roadmap/run.py --replay runs/roadmap/first/failure.json --out runs/roadmap/first
```

打开 `replay.csv`，从控制时刻 1.00 s 往前找采样时刻 0.84 s。用 `replay.json` 核对全程误差和限幅比例。若只能重现终点位置，回到 [M03](#module-m03) 校时。若结果一致，尝试[独立实现一段反馈控制](#module-m04)。

<a id="module-entry"></a>

### 三种入口与两种结业目标

| 从哪里开始 | 先做哪一步 | 怎样走到迁移验证 |
|---|---|---|
| 传统先行，只有 CPU | 跑共用样例的站立与单步，查第一次支撑切换 | M00 → M01 → M02，接 M03 与 M04。用 M04 做 M05，再带估计与反馈证据进 M08 |
| 学习先行，想练 PPO 或已有策略 | 先检查示范的观测与动作是否对齐。已有策略时复跑一次速度指令 | M00 → M01 后可并行做 M02 → M04 和 M06。两者汇合进 M07，部署前补 M03，再进 M08 |
| 已有项目，有控制器或策略 | 用自己的基线复跑一段正常指令，再回放一帧过期指令 | 用同等证据抵扣已掌握的模块。交出 M03 观测记录和 M04 限幅、反馈记录，带基线直接进 M08 |

**90 天起步**可在一条控制分支完成 T3 仿真回归后结束。只有 CPU 时可用低维模型或已有策略。回放与调用权重只能说明已复现相应环节，独立实现和训练另交证据。

**完整结业**要补齐另一条分支，在同一任务对照 M05 与 M07。M04 后即可并行做 M09，备齐 M06 与 M09 后分别做 M10 和 M11，最后在 [M12](#module-m12) 运行一次连续任务。全程可用仿真。先做具身应用的读者可先交 M09–M11 的固定基座项目。

<a id="module-map"></a>

### 模块与章节对照

点击模块名直达练习，L 编号保留原正文与[视频章节](#roadmap-video)的读法。先修栏的“＋”表示同时具备，“或”表示任选一项。已有 M03 和 M04 的验证记录时，完成第一条运控分支即可进入 M08。其他阅读链接用于查阅，按项目选读。

| 模块 | 最小先修 | 从哪里进入 | 动手结果 |
|---|---|---|---|
| [M00 工程起步与安全](#module-m00) | 无 | [L−1](#l1-序言机器人技术栈全景--怎么读这条路线)、[90 天项目](#project-90-days) | 复跑命令、异常日志、停止条件 |
| [M01 数学与数值计算](#module-m01) | M00 | [L0](#l0-数学与编程基础)、[L1](#l1-机器人学骨架) | 坐标往返与数值误差曲线 |
| [M02 本体与动力学](#module-m02) | M01 | [L1](#l1-机器人学骨架)、[L2](#l2-动力学与刚体建模) | 关节顺序、雅可比和重力矩自检 |
| [M03 状态估计与标定](#module-m03) | M02 | [L2 观测对照](#observation-replay)、[状态估计](../wiki/concepts/state-estimation.md) | 估计误差与闭环误差的对照 |
| [M04 反馈、力控与实时基础](#module-m04) | M02 | [L3](#l3-控制基础与最优化) | 离散极点、恢复曲线、限幅记录 |
| [M05 规划与传统运控](#module-m05) | M04 | [L4](#l4-人形运动控制主干)、[传统控制](depth-classical-control.md) | 足端参考到关节指令的闭环 |
| [M06 数据与机器学习](#module-m06) | M01 | [深度学习基础](../wiki/concepts/deep-learning-foundations.md)、[L5.3](#l5-3-imitation-learning) | 同源隔离、行为克隆与闭环测试 |
| [M07 强化学习与动作跟踪](#module-m07) | M04＋M06 | [L5.1](#l5-1-rl-basics)、[L5.2](#l5-2-rl-locomotion)、[L5.4](#l54-动作重定向) | 平地速度与参考动作两份成绩 |
| [M08 迁移与部署](#module-m08) | M03＋M04＋（M05 或 M07 或已有基线） | [L6](#l6-综合实战)、[L12](#physical-ai-l12-deployment) | 留出验证、跨实现核对、故障回退 |
| [M09 视觉与操作](#module-m09) | M04 | [L7](#l7-system-overview)、[接触操作](depth-contact-manipulation.md) | 从像素定位到抓放及失败分析 |
| [M10 表征与指令动作](#module-m10) | M06＋M09 | [L8](#physical-ai-l8-transformer)、[L9](#physical-ai-l9-action-generation)、[L10](#physical-ai-l10-vla) | 语言条件动作与重规划对照 |
| [M11 预测、决策与智能体](#module-m11) | M06＋M09 | [L11](#physical-ai-l11-world-model)、[智能体机器人](depth-agentic-robotics.md) | 同初态比较有无预测重规划 |
| [M12 全栈项目](#module-m12) | M05＋M07＋M08＋M09＋M10＋M11 | [移动操作](depth-loco-manipulation.md)、[具身测评](depth-embodied-eval.md) | 连续取放、独立核验和失败恢复 |

<a id="practice-evidence"></a>

### 五级验收

**学习深度**描述要掌握的能力。A 能解释用途和边界，B 能推导并说明假设，C 能独立实现、调试和定位失败，D 能复现、设计公平对照并提出可检验的改进。主线练习以 C 为目标，辅助概念到 A 或 B，研究选做可到 D。

**验收等级**按实际完成的实验写明证据范围。研究可以基于仿真开展，例如标注 **T3＋T5（限仿真）**。硬件效果仍需单独实测。

| 等级 | 至少交付什么 |
|---|---|
| T1 理论 | 说明输入输出、单位、假设和适用边界，能解释关键关系 |
| T2 实现 | 提供可复跑的程序、配置和边界测试 |
| T3 仿真 | 提供闭环基线、扰动条件、通过判据与失败回放 |
| T4 实测 | 写清实际接入的设备、保护条件和工况。目标板、部件台架与整机分别报告，只对测过的对象下结论 |
| T5 科研 | 复现代表方法，做同预算对照、消融和独立测试，报告不确定性、失败案例及可验证的改进假设 |

<a id="module-m00"></a>

### M00 工程起步与安全

- **准备**　CPU 即可。会读改 Python 就从[共用样例](../examples/roadmap/README.md)起步。记下代码提交、Python 与依赖版本、模型、控制周期、初态、种子和运行命令。
- **动手**　先写明哪些量超限就停、谁能恢复。复跑相同配置两次，再在仿真中制造一次观测异常。对齐正常与异常日志，沿采样、估计、指令、执行逐帧找首个差异。
- **验收**　T2 在干净环境中复跑，说明数值容差、首个错误和修复方法。T3 再验证保护和复测结果。若异常后仍沿用过期指令，回到[安全控制](depth-safe-control.md)检查保护条件。
- **独立实现与对照**　参照[回放脚本](../examples/roadmap/run.py)写两种日志比较器。先逐行比较，再按种子、控制器、工况和控制时刻配对。在一份日志副本中删去中间一帧，另改后面一帧的速度。哪种方法能同时定位缺帧和首次数值超差，且不把后续正常帧误判为异常？

---

## L0 数学与编程基础

**这条不需要深入，但不能跳过。**

> **场景隐喻：** 你刚拿到一台机器人，但连"它的胳膊指哪个方向"都没法用代码描述——L0 给你"机器人世界的最底层词汇表"：向量、矩阵、旋转、变换。

> **这一层为什么存在：** 之后每一层的公式都把"位姿 / 速度 / 力"当作黑话。没有 L0，每读一行公式都要现场查。

### 英文缩写速查（L0）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SE(3) | Special Euclidean Group in 3D | 三维刚体位姿（旋转 + 平移）的数学群。 |
| SO(3) | Special Orthogonal Group in 3D | 三维旋转矩阵构成的群；\(R^\top R=I,\ \det R=1\)。 |
| PoE | Product of Exponentials | 用关节螺旋轴的矩阵指数连乘表示正运动学。 |
| FK | Forward Kinematics | 关节变量 → 末端位姿（L0 常先接触概念，L1 深入）。 |
| QP | Quadratic Programming | 二次规划；后续 MPC / WBC 的基础优化形式。 |
| SVD | Singular Value Decomposition | 奇异值分解；理解雅可比秩、冗余度时常用。 |

### 前置知识
- 高中数学 + 一点微积分直觉
- 会写 Python（能读、能改、能跑通）

### 核心问题
- 线性代数在机器人里到底怎么用（矩阵、向量、变换）
- 优化问题的直觉是什么

### 推荐做什么
- 把 Python / NumPy / Pinocchio 环境的代码跑通一套
- 不用刷题，但要有手感和直觉
- 用 Modern Robotics 配套 Python 库跑通 `MatrixExp3`、`MatrixExp6`、`FKinSpace` 这类最小函数，确认自己能把矩阵指数和刚体位姿变换连起来

### 推荐读什么
- **[线性代数学习策展](../wiki/entities/linear-algebra-curriculum.md)**（L0 主入口）：[Georgia Tech *Interactive Linear Algebra*](https://textbooks.math.gatech.edu/ila/) + [Axler *Linear Algebra Done Right* 4e（PDF）](https://linear.axler.net/LADR4e.pdf) + [3Blue1Brown 几何直觉](https://www.3blue1brown.com/topics/linear-algebra)；扩展材料（Strang 18.06 等）见策展页
- [Modern Robotics](../wiki/entities/modern-robotics-book.md) Ch 2-3：Configuration Space、Rigid-Body Motions
- [SE(3) 表示](../wiki/formalizations/se3-representation.md)
- [旋转表示方法对比（SO(3)）](../wiki/comparisons/so3-rotation-representations.md) — 欧拉 / 四元数 / 矩阵 / so(3) / 6D 优劣与选型
- [Pinocchio](../wiki/entities/pinocchio.md) / [Crocoddyl](../wiki/entities/crocoddyl.md)
- 背景偏 **工业臂 / 非科班自学**：[开源机器人学学习指南（qqfly）](../wiki/entities/learn-robotics-qqfly-guide.md) 的 Craig 入门与编程实践清单

### 学完输出什么
- 能用 NumPy 写简单矩阵运算
- 能跑通一个机械臂正运动学 Demo

### 自测题（学完应能答出）
- 旋转矩阵 \(R\) 为什么不能直接做加法 / 插值？想插值两个朝向你会用什么替代？
- 给定 SE(3) 元素 \(g = (R, p)\)，向量 \(v\) 在新坐标系下表示是什么形式？
- 矩阵指数 \(\exp([\omega]_\times)\) 和欧拉角 / 四元数描述旋转，分别的优劣是什么？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  A[需要插值 / 组合两个朝向] --> B{"在 SO(3) 流形上操作?"}
  B -->|否：逐元素加减| X["结果一般不正交，跳出 SO(3)"]
  B -->|是| C{更偏好哪种表示?}
  C -->|四元数| D[SLERP 插值]
  C -->|旋转矩阵 / 李代数| E["$$R(t)=R_0\exp\!\big(t\log(R_0^{\mathsf T}R_1)\big)$$"]
  F["SE(3) 作用在几何对象"] --> G{点还是方向向量?}
  G -->|点| H["$$v' = Rv + p$$"]
  G -->|方向，不受平移| I["$$v' = Rv$$"]
```

<ol>
<li><strong>R 为何不能直接相加 / 插值：</strong> 旋转矩阵属于 SO(3) 流形（\(R^\top R=I,\ \det R=1\)），不是向量空间；逐元素相加或线性插值后一般不再正交，会跳出 SO(3)。插值朝向要在流形上做：四元数 SLERP，或在李代数上 \(R(t)=R_0\exp\!\big(t\log(R_0^\top R_1)\big)\)。</li>
<li><strong>SE(3) 作用在点 / 向量：</strong> 齐次坐标下 \(\tilde v' = g\,\tilde v\)，展开即 \(v' = Rv + p\)（点，受平移）；若 \(v\) 是自由方向向量（不受平移），则只旋转 \(v' = Rv\)。关键是区分"点"与"方向"。</li>
<li><strong>矩阵指数 / 欧拉角 / 四元数：</strong> 旋转矩阵 + 矩阵指数无奇异、可直接复合、与 twist / 李代数统一（PoE、Jacobian 都基于它），但 9 数 + 6 约束冗余；欧拉角仅 3 数、直观，但有万向锁奇异、不唯一、插值差；四元数 4 数、无奇异、复合 / SLERP 高效稳定，但双重覆盖（\(q\) 与 \(-q\) 表示同一旋转）。工程上内部计算用四元数、链式 FK 用矩阵 / 矩阵指数、欧拉角只做人读的输入输出。</li>
</ol>
</details>

<a id="module-m01"></a>

### M01 数学与数值计算

- **准备**　CPU 与 NumPy 即可。用 \(T_{AB}\) 表示把 B 系坐标变到 A 系的[刚体变换](../wiki/formalizations/se3-representation.md)，长度用米，角度用弧度。
- **动手**　绕 z 轴正转 90° 再沿 A 系 x 轴平移 1 米。把 B 系点 (1, 0, 0) 变到 A 系，再逆变换。用不同步长做中心差分，和旋转后点坐标对角度的解析导数对照。再让最小二乘矩阵的两列接近平行，给观测加小扰动。
- **验收**　T2 同时核对正向结果 (1, 1, 0) 和往返误差，防止正逆约定一起写反。画步长与误差曲线，解释舍入误差、条件数与解的波动。把坐标约定带到[建模与数字孪生](depth-robot-modeling-digital-twin.md)。
- **独立实现与对照**　按[线性代数选读](../wiki/entities/linear-algebra-curriculum.md)从正规方程转到 QR 分解，自己写正交化和三角回代。构造两列线性无关的矩阵，用已知参数生成观测，在相同精度和扰动下逐步缩小列夹角。两种解的残差都很小时，参数误差还会相近吗？记录求解失败的夹角。

---

## L1 机器人学骨架

**这条是所有后续内容的基座，跳过后面一定会补。**

> **场景隐喻：** 你盯着机器人胳膊关节角度的变化，能不能马上脑补出末端走出的轨迹？L1 教你这个翻译器：关节空间 ↔ 任务空间。

> **上一层的局限：** L0 让你能写矩阵运算，但还不知道"机器人的关节角"和"末端位姿"是什么映射；L1 把这个翻译器搭起来。

### 英文缩写速查（L1）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FK | Forward Kinematics | 关节角 → 末端位姿。 |
| IK | Inverse Kinematics | 末端目标 → 关节角；6R 臂常有多组解。 |
| DH | Denavit–Hartenberg | 经典连杆参数化；本路线更推荐 PoE / twist。 |
| PoE | Product of Exponentials | 螺旋轴 + 矩阵指数描述开链 FK。 |
| \(J\) / Jacobian | Manipulator Jacobian | 关节速度 → 末端 twist 的线性映射。 |
| Twist | Spatial Velocity (6D) | 刚体瞬时速度（角速度 + 线速度）。 |
| Screw | Twist + Pitch | 螺旋运动；PoE 中关节轴即 screw axis。 |
| Wrench | Spatial Force (6D) | 力 + 力矩的六维广义力。 |
| Ad | Adjoint Transformation | 在不同坐标系间变换 twist / wrench 的 \(6\times6\) 矩阵。 |

**这一层建议分三步走，不要一口气啃完：**

1. **L1.1 SE(3)、旋转与刚体变换** — 把"位姿"用数学描述清楚（旋转矩阵、齐次变换、Twist / Screw Axis、矩阵指数 / PoE）。这是后面所有内容的字母表。
2. **L1.2 正逆运动学（FK / IK）** — 关节角 ↔ 末端位姿。先用 PoE 公式手写 FK 验证 Pinocchio 的输出再说。
3. **L1.3 雅可比与速度运动学** — 关节速度 ↔ 末端速度，space Jacobian 与 body Jacobian 的区别；这是 L4 任务空间控制的入门钥匙。

> 这三步共用下方同一份"推荐做什么 / 推荐读什么 / 学完输出什么"清单，按上面的顺序推进即可。

### 前置知识
- L0 内容
- 刚体在三维空间里怎么旋转、怎么描述朝向

### 核心问题
- 机器人每个关节的角度和末端执行器位置是什么关系
- 怎么用数学描述这件事
- 正逆运动学是什么
- 为什么 twist、screw axis、PoE 比只记 D-H 参数更适合接后面的 Pinocchio / TSID / WBC

### 推荐做什么
- 用 Pinocchio 或 Robotics Toolbox 建模一个简单机械臂
- 写出正运动学和逆运动学代码
- 理解雅可比矩阵是什么
- 用 Modern Robotics 的 PoE 公式手写一个 2-3 自由度机械臂的 `FKinSpace` / `JacobianSpace`，再和 Pinocchio 输出对齐

> **动手试一试 · [0.3 同一个目标，手臂有几种姿势？](https://modernrobotics.ru/en/lessons/0-3-kinematika-i-upravlenie.html#kin)**
>
> 左图调肩、肘角度，让夹爪碰到目标。右图把目标从两条虚线圆之间拖到外圈以外。在哪些位置能看到两种解，哪里一个解也没有？

### 推荐读什么
- [Modern Robotics](../wiki/entities/modern-robotics-book.md) Ch 4-6：Forward Kinematics、Velocity Kinematics、Inverse Kinematics
- [正向运动学](../wiki/formalizations/forward-kinematics.md) / [逆运动学](../wiki/formalizations/inverse-kinematics.md) / [雅可比矩阵](../wiki/formalizations/robot-jacobian.md)（深蓝《具身智能基础》08–10）
- [斯坦福《机器人学导论》(B站)](https://www.bilibili.com/video/BV17T421k78T/)
- 跑通 Pinocchio 官方 Tutorial
- [Humanoid Robot](../wiki/entities/humanoid-robot.md)
- [Floating Base Dynamics](../wiki/concepts/floating-base-dynamics.md)

### 学完输出什么
- 能自己建模一个简单机器人并计算正逆运动学
- 能解释雅可比矩阵在机器人里是什么、有什么用
- 能区分 space Jacobian 与 body Jacobian，并知道它们在任务空间控制里如何进入速度/力映射

### 自测题（学完应能答出）
- 给定 space Jacobian \(J_s\)，怎么算 body Jacobian \(J_b\)？两者在任务空间速度控制里的应用差别在哪？
- 6 自由度机械臂的 IK 一般有几组解？"肘部上 / 肘部下"是怎么来的？
- PoE 公式相比 D-H 参数最大的工程优势是什么？为什么 Pinocchio / TSID 都建立在 twist / screw 上？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart LR
  Js["$$\mathbf{J}_s$$"] --> Ad["$$\mathrm{Ad}(T_{bs})$$"]
  Ad --> Jb["$$\mathbf{J}_b$$"]
  Tgt[任务目标定义在哪个坐标系?] -->|世界 / 固定基| UseS[用 space Jacobian]
  Tgt -->|末端体坐标系| UseB[用 body Jacobian]
```

```mermaid
flowchart TD
  IK[6R + 球腕 IK] --> S{肩前 / 后}
  S --> E{肘上 / 下}
  E --> W{腕翻转}
  W --> Eight["$$\text{最多 }2^3=8\text{ 组解}$$"]
```

<ol>
<li><strong>space ↔ body Jacobian：</strong> \(J_b = [\mathrm{Ad}_{T_{bs}}]\,J_s\)，其中 \(T_{bs}=T_{sb}^{-1}\)、\([\mathrm{Ad}]\) 为 6×6 伴随矩阵。\(J_s\) 把关节速度映射到"在固定基坐标系下表达的"末端 twist，\(J_b\) 映射到"在末端体坐标系下表达的"twist。目标定义在哪个坐标系就用对应 Jacobian：视觉伺服 / 末端力控常用 \(J_b\)，世界系目标用 \(J_s\)。</li>
<li><strong>IK 解的个数：</strong> 带球型手腕的 6R 机械臂最多 8 组解，来自肩前 / 后、肘上 / 下、腕翻转三个二元选择（\(2^3=8\)）；一般非球腕 6R 最多可达 16 组。"肘上 / 肘下"来自求肘关节角时的 \(\pm\) 二次解——同一末端位姿，肘可朝上拱或朝下拱。</li>
<li><strong>PoE 相比 D-H：</strong> PoE 只需各关节螺旋轴 + 零位姿，几何清晰、无需在每个连杆摆 D-H 坐标系（D-H 对零位 / 坐标选取敏感、对树形与浮动基不友好）；且 PoE 天然用 twist / screw 表达，与速度运动学（Jacobian 的列即变换后的螺旋轴）、wrench、李群 / 李代数、动力学是同一套语言。Pinocchio / TSID 全程基于 twist / wrench / SE(3)，所以 PoE 衔接无缝。</li>
</ol>
</details>

---

## L2 动力学与刚体建模

**从运动学到动力学，是控制机器人最重要的跳跃。**

> **场景隐喻：** 你给机器人一个力矩，它会怎么动？L2 把"几何空间"升级成"力学空间"——从描述位姿过渡到描述运动和力的因果关系。

> **上一层的局限：** L1 运动学只回答"关节角速度 ↔ 末端速度"是怎么映射的，但不能回答"加多大力矩才能让它产生这个加速度"。没有动力学，你只能做位置控制，碰到接触、高速运动、力交互就崩。

### 英文缩写速查（L2）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RNEA | Recursive Newton–Euler Algorithm | 逆动力学：\((q,\dot q,\ddot q)\to\tau\)，\(O(n)\)。 |
| CRBA | Composite Rigid Body Algorithm | 组装质量矩阵 \(M(q)\)，\(O(n^2)\)。 |
| ABA | Articulated Body Algorithm | 正动力学：\(\tau\to\ddot q\)，\(O(n)\)，仿真常用。 |
| FB | Floating Base | 底座不固定；人形躯干为 6 自由度浮动基。 |
| CoM | Center of Mass | 质心位置；与 centroidal 动量紧密相关。 |
| CMM | Centroidal Momentum Matrix | 广义速度 → 6D 质心动量的映射 \(h_g=A_g\dot q\)。 |
| ID | Inverse Dynamics | 给定运动求所需广义力。 |
| FD | Forward Dynamics | 给定广义力求加速度。 |

**这一层建议分两步走：**

1. **L2.1 单刚体 / 固定基开链动力学** — 质量矩阵 \(M(q)\)、科里奥利 / 重力项、正逆动力学（RNEA / CRBA / ABA）。先把 Pinocchio 的 API 跑通，对照 Modern Robotics Ch 8 验证。
2. **L2.2 浮动基与接触动力学** — 把固定基的方法推广到没有固定底座 + 间歇接触的人形机器人。重点：浮动基状态表示、接触约束如何写成 Jacobian、Centroidal Momentum Matrix 的物理意义。

> 重要：进 L4 前 L2.2 必须懂，否则 LIP / Centroidal MPC / WBC 全是"魔法"。

### 前置知识
- L1 内容（运动学）
- 一点微积分和常微分方程直觉

### 核心问题
- 关节力矩怎么驱动机器人运动
- 质量矩阵、重力项、科里奥利项是什么
- 浮动基系统（人形机器人的躯干）为什么不能用固定基方法
- wrench、Jacobian transpose、虚功原理如何把任务空间力映射到关节力矩

### 推荐做什么
- 用 Pinocchio 写一个单刚体动力学正逆动力学 Demo
- 理解 centroidal dynamics 的基本形式
- 理解浮动基系统的状态表示问题
- 用 Modern Robotics Ch 8 的开链动力学接口跑一遍 `InverseDynamics` / `MassMatrix` / `ForwardDynamics`，再对照 Pinocchio 的 RNEA / CRBA / ABA

### 推荐读什么
- [Modern Robotics](../wiki/entities/modern-robotics-book.md) Ch 5、Ch 8：Statics、Dynamics of Open Chains
- Featherstone 《Robot Dynamics》相关章节
- Pinocchio 文档的 Centroidal 部分
- [Floating Base Dynamics](../wiki/concepts/floating-base-dynamics.md)
- [Gravity Compensation](../wiki/concepts/gravity-compensation.md) — $g(q)=\mathrm{RNEA}(q,0,0)$ 的控制用法
- [Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md)
- [Contact Dynamics](../wiki/concepts/contact-dynamics.md) / [Contact Wrench Cone](../wiki/formalizations/contact-wrench-cone.md)

### Physical AI 视角补充：摩擦 · 执行器 · 状态估计

神经网络最终控制的不是"理想刚体"，而是 **带摩擦、带延迟、带饱和的电机 + 传动**，并且它看到的状态是 **估计值** 而不是真值。这三件事是 L6 sim2real gap 的主要来源，在 L2 先建立概念：

- **摩擦**：库仑 + 粘滞 + Stribeck，减速器越大越明显 → [关节摩擦模型](../wiki/concepts/joint-friction-models.md) / [摩擦补偿](../wiki/concepts/friction-compensation.md)
- **执行器 / 电机**：力矩常数、饱和、带宽、电流环；仿真里常被理想化 → [显式 / 隐式执行器建模](../wiki/concepts/implicit-explicit-actuator-modeling.md) / [Actuator Network](../wiki/methods/actuator-network.md)
- **状态估计**：浮动基位姿 / 速度靠 IMU + 编码器融合，policy 的观测质量取决于它 → [State Estimation](../wiki/concepts/state-estimation.md)

> **动手试一试 · 关节推得动吗？位置估得准吗？**
>
> [0.2 减速器](https://modernrobotics.ru/en/lessons/0-2-ustroystvo-robota.html#gear) · 点 `Push both`。同样的外力下，哪个关节更难被推动？对照表里的摩擦和惯量找原因。
>
> [0.4 状态估计](https://modernrobotics.ru/en/lessons/0-4-otsenka-sostoyaniya-i-planirovanie.html#kalman) · 在 `Dropout` 这一步，测距仪会中断 3 秒。观察卡尔曼滤波器标出的位置范围。信号中断和恢复时，这个范围怎么变？

### 学完输出什么
- 能解释正逆动力学在机器人控制里的作用
- 能理解 centroidal dynamics 为什么重要
- 对"这个力矩能让机器人产生什么运动"有直觉
- 能把"任务空间力 / 接触 wrench → 关节力矩"的关系写成 Jacobian transpose 形式

<a id="module-m02"></a>

### M02 本体与动力学

- **准备**　CPU 加刚体库，选一份 [URDF 或 MJCF](../wiki/methods/robot-model-description-workflow.md)。列出基座、轴向、关节名与索引、零位、限位、质量和惯量单位。
- **动手**　给左右关节不同的小角度，只在仿真中对调输入次序。逐关节对足端位置做中心差分，与同一坐标系下[雅可比](../wiki/formalizations/robot-jacobian.md)的平移部分比较。固定基座，令速度和加速度为零，用重力势能对关节角的梯度核对保持姿态所需的力矩。
- **验收**　T2 报告出错的关节名、最大差分误差和重力矩残差。另用不可达目标检查逆运动学能否明确返回失败。T3 再在双足静立仿真中对照总质量乘重力加速度与足底竖直支撑力之和，超差先查[模型与接触](depth-robot-modeling-digital-twin.md)。
- **独立实现与对照**　用同一雅可比写出伪逆更新，再按 [Wampler 的阻尼最小二乘法](../wiki/entities/paper-wampler-damped-least-squares-ik.md)加入阻尼。让腿逐渐伸直，每个姿态都沿最小奇异值对应的任务方向给相同微小位移。阻尼能把关节增量压到限值内吗？用正运动学量出这一步损失的足端精度。

<a id="observation-replay"></a>

### 观测对照练习 · 站立为什么会晃

1. 在仿真中固定初态、指令和控制器，保存带时间戳的基座姿态真值、IMU、编码器、估计姿态及关节指令。可先用现成站立控制器。
2. 离线回放同一段传感记录，分别用原始输入和延迟一个采样周期的输入运行估计器。按同一控制时刻对齐真值，比较躯干俯仰角的均方根误差。
3. 从同一初态分别闭环重跑两组，比较站立时长、姿态跟踪误差和力矩饱和次数。若估计误差先增大，再出现动作振荡，回查时间戳。若估计正常而指令长期饱和，回查 [L3 的关节反馈](#policy-vs-low-level-controller)。

只有离线日志时，可以交估计误差表，注明尚未验证闭环稳定性。接触切换下的验证见[传统控制纵深](depth-classical-control.md)。

### 自测题（学完应能答出）
- 写出固定基开链机器人动力学方程标准形式，分别解释 \(M(q)\)、\(C(q,\dot q)\dot q\)、\(g(q)\) 的物理意义。
- 为什么浮动基系统的状态需要 \((q, \dot q, \text{base pose}, \text{base vel})\) 而不能只用 \((q, \dot q)\)？
- 给定接触点 Jacobian \(J_c\) 和环境对机器人的接触力 \(f_c\)，对应的广义力是什么？为什么在浮动基 WBC 中不能直接把它当作关节驱动力矩？
- RNEA / CRBA / ABA 分别求什么、计算复杂度差异在哪？Pinocchio 里典型一个 1 kHz 控制循环你会用哪个？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart LR
  fc["接触力<br/>$$f_c$$"] --> Jt["$$\mathbf{J}_c^{\mathsf{T}}$$"]
  Jt --> Qc["广义接触力<br/>$$Q_c = J_c^{\mathsf{T}} f_c$$"]
  Qc --> WBC[WBC：联合动力学与接触约束求关节力矩]
```

```mermaid
flowchart TD
  Need{控制循环要什么?}
  Need -->|逆动力学前馈| RNEA["RNEA<br/>$$O(n)$$"]
  Need -->|质量矩阵| CRBA["CRBA<br/>$$O(n^2)$$"]
  Need -->|正向积分| ABA["ABA<br/>$$O(n)$$"]
```

<ol>
<li><strong>固定基动力学标准形式：</strong> \(M(q)\ddot q + C(q,\dot q)\dot q + g(q) = \tau\)。\(M(q)\)：对称正定质量 / 惯量矩阵，刻画产生加速度所需的广义力（惯性）；\(C(q,\dot q)\dot q\)：科里奥利与离心项，源于惯量随构型变化及速度耦合；\(g(q)\)：重力广义力。</li>
<li><strong>浮动基为何需 base 状态：</strong> 浮动基躯干没有固定底座，其 6 维位姿本身是自由变量。只用关节量 \((q,\dot q)\) 无法表达整机在世界中的平移 / 旋转与动量，也写不出 CoM / ZMP / 接触等平衡约束，故状态须含 base pose 与 base vel，总维度约为 \((n+6)\) 位姿 + \((n+6)\) 速度。</li>
<li><strong>接触力到广义力：</strong> 虚功给出 \(Q_c = J_c^\top f_c\)，其中 \(f_c\) 是环境对机器人的接触力。浮动基下 \(Q_c\) 含基座与关节分量，不能直接等同于关节驱动力矩 \(\tau\)；须满足 \(M\dot v+h=S^\top\tau+J_c^\top f_c\)，其中 \(v\) 为广义速度、\(S\) 选取驱动关节。WBC 联合动力学、接触运动学、摩擦与力矩限幅求 \((\dot v,f_c,\tau)\)；固定基静力学的末端施力关系不能直接替代这一步。</li>
<li><strong>RNEA / CRBA / ABA：</strong> RNEA 求逆动力学（由 \(q,\dot q,\ddot q\) 得 \(\tau\)），\(O(n)\)；CRBA 求质量矩阵 \(M(q)\)，\(O(n^2)\)；ABA 求正动力学（由 \(\tau\) 得 \(\ddot q\)），\(O(n)\)。1 kHz WBC 循环要的是逆动力学 / 力矩前馈，用 RNEA（需要 \(M\) 喂给 QP 时再配 CRBA）；ABA 主要用于仿真器正向积分。</li>
</ol>
</details>

<a id="module-m03"></a>

### M03 状态估计与标定

- **准备**　用 CPU 读[共用样例](../examples/roadmap/README.md)的观测与控制记录。做完整[观测对照](#observation-replay)时另取带 IMU、关节编码器和足接触的仿真日志。区分采样时刻、接收时刻和控制时刻，校准传感器坐标与时钟偏移。[接触融合实验](depth-state-estimation.md#lab-n1)用相同传感器流对照三种速度估计，再看它们如何改变控制误差。
- **动手**　按控制时刻只取当时已到达的样本。比较纯惯导与[接触辅助估计](../wiki/concepts/contact-estimation.md)，分别注入偏置、丢帧、支撑足滑移。滑移时检查“支撑足静止”假设，撤掉不可信的零速约束后再跑。真值仅供评分。
- **验收**　T2 列出基座速度、姿态误差及置信度随时间的变化。用两条相差固定水平平移的轨迹说明，仅靠惯导和相对运动不能确定全局水平原点。T3 在同一反馈下复测，记录首次估计异常和首次指令饱和的先后。将误差表带到[传统控制](depth-classical-control.md)或 [M08](#module-m08)。
- **独立实现与对照**　从[接触融合代码](../examples/roadmap/estimation.py)里的速度预测出发，自己写一维卡尔曼更新。先固定观测噪声方差，再在归一化新息过大时增大方差。重放同一段滑移和恢复日志，只用当时可得的观测。降权能否减小滑移段的峰值误差，又不延长恢复后的收敛时间？

---

## L3 控制基础与最优化

**没有控制理论，后面的 MPC / WBC / RL 全都接不上。**

> **场景隐喻：** 你已经能算"力矩 ↔ 加速度"了，但现在的问题是：具体每一时刻该输出多少力矩，机器人才能**按你想的**轨迹运动？L3 把"算力矩"升级成"在线决策力矩"。

> **上一层的局限：** L2 动力学告诉你"输入力矩 → 输出加速度"的物理关系，但不告诉你"现在该输入多少力矩"——这是控制器的工作。L3 是 L4 所有方法（LIP / MPC / WBC）的底层语法。

### 英文缩写速查（L3）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OCP | Optimal Control Problem | 最优控制问题；MPC / TrajOpt 的数学外壳。 |
| PID | Proportional–Integral–Derivative | 经典反馈；关节级跟踪保底。 |
| LQR | Linear Quadratic Regulator | 无限时域线性二次最优反馈 \(u=-Kx\)。 |
| MPC | Model Predictive Control | 有限时域滚动优化；可含约束。 |
| QP | Quadratic Programming | 二次规划；WBC / 凸 MPC 的核心求解形式。 |
| HQP | Hierarchical Quadratic Programming | 分层 QP；用零空间实现任务优先级。 |
| PD | Proportional–Derivative | 比例–微分控制；常与 computed torque 联用。 |
| CT | Computed Torque Control | 用逆动力学前馈 + 反馈跟踪期望轨迹。 |

### 前置知识
- L2 内容（动力学）
- 一点数值优化直觉（见 [Numerical Optimization Curriculum](../wiki/entities/numerical-optimization-curriculum.md)）

### 核心问题
- PID / LQR / MPC 分别在解决什么问题
- QP（二次规划）是什么，为什么在机器人控制里到处都是
- 最优控制的核心思想是什么
- 轨迹生成、反馈控制和约束优化分别处在控制栈的哪一层

### 推荐做什么
- 用 Python 写一个倒立摆的 LQR 控制器
- 用 qpOASES 或 OSQP 跑一个简单 QP
- 理解 MPC 的滚动时域思想
- 复现 Modern Robotics Ch 9 的三次/五次时间缩放轨迹，并给一个机械臂末端轨迹加 PD / computed torque tracking

> **动手试一试 · [0.3 手臂不晃了，杯子就到位了吗？](https://modernrobotics.ru/en/lessons/0-3-kinematika-i-upravlenie.html#pd)**
>
> 在自由模式下固定 Kp，把阻尼 Kd 从零往上调，观察手臂来回摆动的幅度。再打开重力补偿，比较杯子停稳后离目标还差多远。两次调整各解决了什么问题？

### 推荐读什么
- [Modern Robotics](../wiki/entities/modern-robotics-book.md) Ch 9、Ch 11：Trajectory Generation、Robot Control
- [Underactuated Robotics](https://underactuated.mit.edu/)（Tedrake 的在线讲义；第 8 章 LQR、第 10 章轨迹优化）
- 《Robotics: Modelling, Planning and Control》- Siciliano 相关章节
- [LQR](../wiki/formalizations/lqr.md)
- [Optimal Control](../wiki/concepts/optimal-control.md)
- [Model Predictive Control (MPC)](../wiki/methods/model-predictive-control.md) / [Trajectory Optimization](../wiki/methods/trajectory-optimization.md)
- [Whole-Body Control](../wiki/concepts/whole-body-control.md) / [HQP](../wiki/concepts/hqp.md) / [零空间控制](../wiki/concepts/null-space-control.md)
- [Numerical Optimization Curriculum](../wiki/entities/numerical-optimization-curriculum.md)（数值优化 L0+ 课程地图）、[CMU Optimal Control 2025](../wiki/entities/cmu-optimal-control-curriculum.md)（16-745 公开录像策展）

<a id="policy-vs-low-level-controller"></a>

### Policy ≠ 底层控制器：从 q_target 到电机力矩

**learning policy 和 low-level controller 不是同一个东西。** 绝大多数人形 RL / VLA 策略并不直接输出电流，而是输出关节目标，再由底层控制器闭环：

```mermaid
flowchart TB
  Pol["Policy（RL / IL / VLA）<br/>10–50 Hz 量级"] --> Tgt["q_target / τ_ff<br/>（或末端 / 质心任务）"]
  Tgt --> LL["PD / 阻抗 / WBC<br/>更高频闭环"]
  LL --> Tau["τ（关节力矩指令）"]
  Tau --> Mot["电机驱动器 · 电流环"]
  Mot -. 编码器 q, q̇ .-> LL
```

最常见的一层就是关节 PD（"MIT-style PD"，常称 MIT 模式：驱动器同时接收 \(q_{des}, \dot q_{des}, K_p, K_d, \tau_{ff}\) 五个量并在驱动器内闭环；这种接口形式随 [MIT Mini Cheetah](../wiki/entities/mit-mini-cheetah.md) 开源驱动器普及）：

$$\tau = K_p\,(q_{des} - q) + K_d\,(\dot q_{des} - \dot q) + \tau_{ff}$$

| 控制模式 | 上层给什么 | 适合 | 与 policy 的关系 |
|---------|-----------|------|-----------------|
| **Position Control** | \(q_{des}\)（高增益） | 工业臂、慢速精确定位 | 刚性大，接触冲击差 |
| **Velocity Control** | \(\dot q_{des}\) | 轮式、底盘 | 人形关节少用 |
| **Torque Control** | \(\tau\) | WBC / 力控 / 高动态 | 需要准确动力学与电机模型 |
| **Impedance / PD（MIT-style）** | \(q_{des}, K_p, K_d, \tau_{ff}\) | 人形 RL 的主流动作空间 | policy 出 \(q_{des}\)，\(K_p, K_d\) 决定"软硬" |
| **Whole-Body Control / QP / MPC** | 任务空间目标 | 多接触、多任务 | 见 [L4](#l4-人形运动控制主干)，也可作为 policy 的下层 |

- 重点不是公式推导，而是：**同一个 policy 换一套 \(K_p, K_d\) 或控制频率，真机行为就会变**——这是 L6 sim2real 的第一类坑。
- 延伸：[PID Control](../wiki/methods/pid-control.md) · [阻抗控制](../wiki/concepts/impedance-control.md) · [Computed Torque Control](../wiki/methods/computed-torque-control.md) · [人形 RL 的 PD 增益怎么设](../wiki/queries/legged-humanoid-rl-pd-gain-setting.md)

### 学完输出什么
- 能解释 LQR 和 MPC 的区别
- 能理解 QP 在 WBC 里是解决什么问题的
- 能自己搭一个简单模型的 MPC
- 能说明 computed torque、PD、阻抗控制与后续 WBC 任务控制之间的关系

### 自测题（学完应能答出）
- LQR 和 MPC 在什么条件下可得到相同反馈律？为什么有限时域或轨迹跟踪本身并不意味着必须用 MPC？
- 给一个 QP 问题，怎么判断它是不是凸的？为什么 WBC 强烈倾向于凸 QP？
- HQP（Hierarchical QP）的"优先级"是怎么从数学上实现的（提示：null-space projection）？
- 阻抗控制和导纳控制的本质区别是什么？什么时候用前者、什么时候用后者？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  Start[线性二次最优控制] --> C1{"需显式在线处理约束 / 重规划?"}
  C1 -->|是| MPC[考虑 MPC / 在线优化]
  C1 -->|否| LQR[LQR / 时变 LQR / 轨迹跟踪]
  LQR --> Eq["LTI 无约束 + Riccati 稳态终端代价<br/>有限时域 MPC 也可复现无限时域 LQR"]
  Imp[力控交互选型] --> I1[可测力 + 力矩驱动?]
  I1 -->|是| Imped[阻抗：运动进、力出]
  I1 -->|否 位置驱动 + 刚性环境| Adm[导纳：力进、运动出]
```

<ol>
<li><strong>LQR 与 MPC 何时等价：</strong> 对线性时不变、无约束的离散系统，若 \((A,B)\) 可镇定、\((A,Q^{1/2})\) 可检测，且 \(Q\succeq0,R\succ0\)，无限时域 LQR 的稳定 Riccati 解 \(P_\infty\) 可作为有限时域 MPC 的终端代价，使每次首步控制同为 \(u=-Kx\)；无需让预测时域趋于无穷。有限时域、时变模型与轨迹跟踪也可用时变 LQR / 线性二次跟踪；需显式在线处理约束或反复重规划时再考虑 MPC，不能把这些场景都写成“必须用 MPC”。</li>
<li><strong>QP 凸性判定：</strong> 目标函数 Hessian 半正定（\(\tfrac12 x^\top P x\) 中 \(P\succeq0\)），约束为仿射等式/不等式，即为凸 QP。最优解存在时，局部最优也是全局最优；<strong>半正定不保证唯一</strong>，严格凸（如 \(P\succ0\)）是唯一性的充分条件。WBC 利用稀疏结构与热启动求解，但是否达到 1 kHz 仍须实测问题规模、求解容差与最坏耗时，不能由凸性直接推出。</li>
<li><strong>HQP 优先级的数学实现：</strong> 用零空间投影（null-space projection）：先在最高优先级任务里求解，低优先级只能在不破坏高优先级的零空间内优化——\(\dot q = J_1^{+}\dot x_1 + N_1 z\)，其中 \(N_1 = I - J_1^{+}J_1\) 是任务 1 的零空间投影，逐层投影。等价地，多层 QP 把上层最优值作为下层的等式约束（lexicographic 求解）。</li>
<li><strong>阻抗 vs 导纳：</strong> 本质是因果方向相反。阻抗控制"输入运动、输出力"：按位置 / 速度偏差经 \(F=K\Delta x + D\Delta\dot x\) 生成力（力矩驱动器，环境刚则自身柔顺）；导纳控制"输入力、输出运动"：按测得外力生成位置参考（位置驱动器）。环境软 / 未知、需高带宽柔顺与碰撞安全（人形腿）用阻抗；驱动器只能精确位置控制、面对刚性环境且要高位置精度（工业装配）用导纳。</li>
</ol>
</details>

<a id="module-m04"></a>

### M04 反馈、力控与实时基础

- **准备**　CPU 即可。用单位惯量、无摩擦的单关节模型，令 \(u=-100q-10\dot q\)，周期 \(h\) 内保持输入。先看[采样周期](../wiki/concepts/digital-control-sampling-period.md)如何影响反馈。
- **动手**　按 \(q_{k+1}=q_k+h\dot q_k+h^2u_k/2\)、\(\dot q_{k+1}=\dot q_k+hu_k\) 组装闭环矩阵。比较 0.01 秒与 0.30 秒的离散极点，再在稳定的一组分别加一拍延迟、抖动和力矩限幅。接触仿真中另改阻抗刚度，记录峰值接触力。
- **验收**　T2 解释无饱和、无延迟时为何前一组极点都在单位圆内，后一组有极点在圆外。T3 交扰动后过冲、恢复时间、饱和比例与超期次数，超过预定边界即中止。把保护条件交给[安全控制](depth-safe-control.md)。
- **独立实现与对照**　沿用 0.01 秒周期，给 PD 加积分项，写出普通 [PID](../wiki/methods/pid-control.md) 和条件积分两版。后一版仅在输出已饱和且积分会加剧饱和时暂停积分。仿真中给相同的位置阶跃，进入饱和后反向。固定增益和力矩上限，条件积分能否缩短反向后的饱和时间并减小过冲？

---

## L4 人形运动控制主干

**这是本路线的核心。**

> **场景隐喻：** 你已经能给机械臂做位置控制，但人形机器人没有固定底座、还要随时切换支撑脚——L4 教你把"通用控制理论"重新组织成"专门给人形用"的分层方法链。

> **上一层的局限：** L3 的方法（PID / LQR / MPC / QP）在固定基机器人上很直接，但人形是浮动基 + 间歇接触 + 高维欠驱动，不能直接套；需要专门的简化模型（LIP / Centroidal）和分层结构（MPC + WBC）。

### L4.0 桥段：怎么把 L1–L3 串成 L4 的方法链

L4 是本路线最陡的台阶。**进入 L4.1 前先建立一个"为什么是这个顺序"的心智模型，比直接看每个子方法重要得多。**

人形控制的核心矛盾是：**全身动力学维度太高、非线性强、接触切换密集**——直接拿 L3 学到的通用 LQR / MPC 套不上去。解决方式不是发明新数学，而是按"模型从粗到细、控制从慢到快"两条轴拆分：

| 轴 | 含义 | 实例 |
|---|---|---|
| **模型粒度** | 用多少状态变量描述机器人 | LIP（3 维）→ Centroidal（6 维 momentum + 接触力）→ 全身动力学（n+6 维） |
| **控制频率** | 在哪个时间尺度上做决策 | Footstep / 高层规划（1–10 Hz）→ MPC（50–200 Hz）→ WBC（1 kHz）|

L4 的方法链就是把这两条轴**串联**起来：

```mermaid
flowchart LR
  L41["<b>L4.1 LIP / ZMP</b><br/>粗模型 · 直觉 / 解析<br/>~ 离线步态生成<br/><em>建立直觉</em>"]
  L42["<b>L4.2 Centroidal</b><br/>中粒度 · 角动量+接触力<br/>~ 离线 / 中层规划<br/><em>引入真实力学</em>"]
  L43["<b>L4.3 TrajOpt / MPC</b><br/>在线滚动求解最优轨迹<br/>~ 50–200 Hz<br/><em>规划未来怎么走</em>"]
  L44["<b>L4.4 TSID / WBC</b><br/>实时分配每关节力矩<br/>~ 1 kHz<br/><em>落到每关节多少力</em>"]

  L41 --> L42 --> L43 --> L44

  classDef stage fill:#142a3a,stroke:#00d4ff,stroke-width:2px,color:#fff
  class L41,L42,L43,L44 stage
```

学每个子方法时，始终用三件事检查自己是否真的学懂：

1. **原理**：这个方法的状态、约束、目标函数分别是什么
2. **最小代码**：能不能用一个小例子把核心 loop 跑通
3. **局限性**：什么情况下会失效，为什么还需要下一层方法接上来

**Modern Robotics 在 L4 的位置：**

- Ch 3–5 提供任务空间位姿、twist、Jacobian、wrench 的统一语言
- Ch 8 解释开链动力学，帮助理解 Pinocchio / TSID 中的逆动力学项
- Ch 9 解释轨迹生成，是 MPC / trajectory optimization 的低维入口
- Ch 11 解释 computed torque、motion control、force control，是理解 WBC 任务层的前置材料

> Modern Robotics 本身不是人形 locomotion 教材，不会直接教 LIP/ZMP、centroidal MPC 或浮动基接触切换；它更像是这条主路线的"语法书"。学 L4 时遇到坐标变换、Jacobian、wrench、逆动力学不清楚，就回到对应章节补。

#### 方法谱系对比表（L4 + L5 一览）

这张表回答"这些名词到底是什么关系、各自适用于哪个场景"。**外行能从这里建立第一手心智地图，资深读者能用来核对自己的分类。**

| 方法 | 状态 / 模型粒度 | 主要约束 | 求解器 | 典型频率 | 典型用途 | 典型局限 |
|------|---------------|---------|--------|---------|---------|---------|
| **PID** | 关节角误差 | — | 解析 | 1 kHz+ | 单关节闭环、基础保底 | 不能处理耦合 / 多约束 |
| **LQR** | 线性化状态空间 | — | Riccati 方程 | 100 Hz+ | 平衡控制 baseline、教学 | 模型必须线性化 |
| **LIP / ZMP** | CoM 3 维 + ZMP | 支撑多边形 | Preview Control / 解析 | 离线 / 100 Hz | 平地步态、平衡判据 | 忽略角动量、忽略高度变化 |
| **Capture Point / DCM** | CoM + 散度型动量 | 支撑多边形 | 解析 | 100 Hz | 实时平衡判据、足端落点决策 | 同 LIP 假设 |
| **Centroidal Dynamics** | CoM 动量 6D + 接触力 | 接触力 cone | QP / NLP | 50–200 Hz | 中层 MPC 模型 | 仍非全身，需配 WBC |
| **Trajectory Optimization** | 全身状态轨迹 | 全动力学 + 接触 | DDP / iLQR / IPOPT | 离线 / 慢 | 离线生成参考轨迹 / 跑酷 | 不实时、初值敏感 |
| **MPC** | 简化模型 / Centroidal | 全约束 | OSQP / qpOASES / Crocoddyl | 50–500 Hz | 在线步态 + 接触力规划 | 模型简化误差、实时性挑战 |
| **TSID / WBC** | 全身关节加速度 | 接触 + 关节限位 + 任务优先级 | HQP / 多层 QP | 1 kHz | 把 MPC 参考落到每个关节力矩 | 依赖准确动力学 |
| **PPO**（RL）| 神经网络策略 | reward + curriculum + DR | 梯度 + 仿真数据 | 训练慢 / 部署快 | 端到端步态、跑酷、复杂地形 | sim2real gap、不可解释 |
| **BC / IL** | 神经网络策略 | 监督数据 | SGD | 训练慢 / 部署快 | 操作、复杂动作迁移 | compounding error |
| **DAgger** | BC + 交互式查询 | 同 BC + 在线纠错 | SGD + 仿真查询 | 训练慢 | 缓解 BC compounding | 需要可查询的 expert |
| **AMP / Motion Prior** | RL + 对抗判别器 | reward + style 判别 | 梯度 + 对抗 | 训练慢 / 部署快 | 风格化动作、模仿 MoCap | 数据采集成本高 |
| **Diffusion Policy** | 神经网络生成 action 序列 | 监督数据 | 去噪 | 训练慢 / 部署中等 | 多模态操作、抓取 | 推理延迟、训练数据要求高 |

**怎么读这张表**：
- 上半（PID → WBC）= model-based，从粗到细、从慢到快依次叠
- 下半（PPO 起）= learning-based，通常补 model-based 难处理的部分（高维、难显式建模、风格化）
- 实际系统通常 **混合使用**：MPC + WBC + RL 策略 prior + IL 数据初始化

<a id="l41-lip--zmp"></a>

### L4.1 LIP / ZMP

> **场景隐喻：** 想象你在走钢丝——身体重心必须始终在脚下不大的支撑面内才不会摔倒。LIP/ZMP 就是把这件事数学化。

> **上一层的局限：** L3 给了你 LQR / MPC 这些通用工具，但人形动力学几十个状态变量、非线性强，直接套太重。LIP / ZMP 是一个**极度简化的模型**（把整机当成"会走的倒立摆"），让你用最少假设理解步行和平衡。

#### 英文缩写速查（L4.1）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LIP | Linear Inverted Pendulum | 固定质心高度的线性倒立摆模型。 |
| ZMP | Zero Moment Point | 支撑多边形内的平衡判据点。 |
| DCM | Divergent Component of Motion | \(\xi=x+\dot x/\omega\)；不稳定模态。 |
| CP | Capture Point | 踩下可渐近停稳的落点。 |
| CoM | Center of Mass | 质心；LIP 水平动力学围绕其展开。 |
| CoP | Center of Pressure | 足底压力中心。 |
| SP | Support Polygon | 支撑多边形；ZMP 须留于其内。 |

**前置知识：** [L2 动力学与刚体建模](#l2-动力学与刚体建模) + [L3 控制基础与最优化](#l3-控制基础与最优化)

**核心问题：** 双足机器人怎么在地上走而不倒

**推荐做什么：**
- 实现一个最简单的 ZMP 步态生成
- 用 LIP 模型生成质心轨迹

**推荐读什么：**
- Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point"
- [LIP / ZMP](../wiki/concepts/lip-zmp.md)
- [Capture Point / DCM](../wiki/concepts/capture-point-dcm.md)
- [ZMP / LIP 形式化](../wiki/formalizations/zmp-lip.md)

**学完输出什么：**
- 能解释 ZMP 和支撑多边形的关系
- 能用 LIP 模型生成简单步行轨迹

**自测题：**
- LIP 模型为什么需要假设 CoM 高度固定？这个假设在跳跃 / 上下楼梯时失效成什么样？
- 走路过程中 ZMP 何时会离开支撑多边形？工程上你怎么从数据里发现这件事？
- DCM / Capture Point 相比 ZMP 多解决了什么问题？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  LIP["LIP 恒定高度<br/>$$z_c$$"] --> Lin["$$\ddot{x}=\tfrac{g}{z_c}(x-x_{\mathrm{zmp}})$$"]
  Break[跳跃 / 楼梯 / 深蹲] --> Vary["$$z_c$$<br/>时变或腾空"]
  Vary --> Need[需变高度 / centroidal / 全身模型]
  Mon[在线监测平衡] --> CoP[算 CoP / ZMP]
  CoP --> Poly{在支撑多边形内?}
  Poly -->|否 / 触界| Fall[翻倒风险：法向力趋零 + IMU 异常]
  DCM[DCM / Capture Point] --> Prev["$$\xi = x + \dot{x}/\omega$$"]
```

<ol>
<li><strong>LIP 为何假设 CoM 高度固定：</strong> 高度 \(z_c\) 恒定时水平动力学线性化为 \(\ddot x = \tfrac{g}{z_c}\,(x - x_{\mathrm{zmp}})\)，解析可解且 CoM 与 ZMP 成线性关系。跳跃时 CoM 高度剧变甚至腾空（接触力为零）、上下楼梯 / 深蹲时 \(z_c\) 持续变化，该线性关系失效，需要变高度模型或 centroidal / 全身动力学。</li>
<li><strong>ZMP 离开支撑多边形：</strong> ZMP 触及 / 越出支撑多边形即将翻倒（脚绕边缘转动、单边接触），此时该侧足底法向力趋零。工程上用足底力 / 力矩或压力阵列实时算 CoP（接触时 ZMP=CoP），看其是否触界；或检测足底一侧法向力趋零并叠加 IMU 出现非预期角加速度。</li>
<li><strong>DCM / Capture Point 多解决了什么：</strong> 它把 LIP 中不稳定的发散模态单独解出：\(\xi = x + \dot x/\omega\)。它前瞻地回答"想一步刹停脚该踩哪"（Capture Point 即踩下去能让 CoM 渐近停住的落点），把控制聚焦在唯一不稳定的一阶模态上，比仅判断"当前是否稳"的 ZMP 更适合实时落点规划与扰动恢复。</li>
</ol>
</details>

---

<a id="l42-centroidal-dynamics"></a>

### L4.2 Centroidal Dynamics

> **场景隐喻：** LIP 把人形当成一根"会走路的杆子"。但实际上挥手、扭腰、抬腿都会产生角动量，杆子模型解释不了——L4.2 给你一个"既不太重又不太轻"的中间模型。

> **上一层的局限：** L4.1 的 LIP 简化了角动量、忽略了腿摆动质量、把支撑多边形当静态约束；真机走起来这些都不能忽略。Centroidal Dynamics 把整机投影到 6D 的 CoM 动量空间——比 LIP 更精确，又比全身动力学简单。

#### 英文缩写速查（L4.2）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CMM | Centroidal Momentum Matrix | \(h_g=A_g(q)\dot q\)；6D 质心动量映射。 |
| CoM | Center of Mass | 质心位置与动量状态的核心量。 |
| AM | Angular Momentum | 角动量；LIP 忽略、centroidal 显式保留。 |
| LM | Linear Momentum | 线动量。 |
| MOR | Model Order Reduction | 模型降阶；centroidal 相对全身动力学的定位。 |
| Wrench | Spatial Contact Wrench | 接触点 6D 力 / 力矩；驱动动量变化。 |

**前置知识：** [L4.1 LIP / ZMP](#l41-lip--zmp)

**核心问题：** LIP 简化太狠了，真实人形平衡和接触力怎么描述

**推荐做什么：**
- 用 centroidal dynamics 建模人形机器人
- 理解 centroidal momentum matrix 是什么

**推荐读什么：**
- Orin et al., "Centroidal dynamics of a humanoid robot"
- [Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md)
- [Contact Dynamics](../wiki/concepts/contact-dynamics.md)

**学完输出什么：**
- 能解释 centroidal dynamics 和 LIP 的区别
- 理解线动量、角动量在平衡控制里的作用

**自测题：**
- Centroidal Momentum Matrix \(A_g(q)\) 的维度是多少？它的零空间在物理上意味着什么？
- 为什么 Centroidal Dynamics 是 "model order reduction" 的一种？它损失了原始全身动力学的什么信息？
- 在 MPC 里使用 Centroidal Dynamics vs 全身动力学，求解延迟会差多少量级？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart LR
  Full["全身<br/>$$(n+6)$$ 维动力学"] --> Proj[投影到 6D 质心动量]
  Proj --> Cent["$$h_g = A_g\dot{q}$$"]
  Cent --> Lost[损失：具体构型 / 关节分布]
  Lost --> WBC2[由下层 WBC 补回]
```

<ol>
<li><strong>CMM 维度与零空间：</strong> \(A_g(q)\) 为 6×(n+6)（浮动基，n 个关节 + 6 维 base），把广义速度映射到 6 维质心动量（3 线动量 + 3 角动量）：\(h_g = A_g(q)\dot q\)。其零空间是"不改变整机线 / 角动量"的内部自运动（如对称挥臂相互抵消、绕 CoM 的内部重构），即动量守恒下的自由度。</li>
<li><strong>为何是 model order reduction：</strong> 它把 \((n+6)\) 维全身动力学投影到 6 维质心动量空间，只保留"合外力 / 力矩 = 动量变化率"\(\big(\dot h_g = \textstyle\sum \text{wrench} + mg\big)\)，用少量状态抓住平衡最关键的量。损失的是各肢体具体构型 / 关节级分布（同一动量可由无穷多构型实现）、关节限位与碰撞——这些由下层 WBC 补回。</li>
<li><strong>求解延迟差多少：</strong> centroidal（6 维 + 接触力，中等规模凸 QP / NLP）单步求解约亚毫秒到几毫秒，可 50–200 Hz 在线；全身动力学 MPC（\((n+6)\) 维含全约束的非线性 OCP）常几十到上百毫秒，二者约差 1–2 个数量级。故在线层多用 centroidal / 简化模型，全身动力学多用于离线 trajopt 或低频。</li>
</ol>
</details>

---

<a id="l43-trajectory-optimization--mpc"></a>

### L4.3 Trajectory Optimization / MPC

> **场景隐喻：** 上一秒看见脚滑——能不能预判未来 2 秒该往哪儿踩、并实时改步态？MPC 就是这件事的数学化：把"未来一小段时间窗"做成一个滚动求解的优化问题。

> **上一层的局限：** L4.2 的 Centroidal Dynamics 给了你一组方程，但**用这些方程在线规划 CoM 轨迹和接触力**还需要再加一层优化（Trajectory Optimization 或 MPC）。这就是从"模型"到"控制器"的过渡。

#### 英文缩写速查（L4.3）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MPC | Model Predictive Control | 滚动时域最优控制；每步只执行首段控制。 |
| TrajOpt | Trajectory Optimization | 对整段或长时域状态–控制轨迹求最优。 |
| OCP | Optimal Control Problem | 动力学 + 代价 + 约束的优化问题表述。 |
| NLP | Nonlinear Programming | 非线性规划；非凸全身 TrajOpt 常用。 |
| DDP | Differential Dynamic Programming | 微分动态规划；局部 TrajOpt 方法。 |
| iLQR | Iterative Linear Quadratic Regulator | 迭代 LQR；局部线性化 TrajOpt。 |
| RH | Receding Horizon | 滚动时域；MPC 与 TrajOpt 在线化的关键思想。 |

**前置知识：** [L4.2 Centroidal Dynamics](#l42-centroidal-dynamics) + [L3 控制基础与最优化](#l3-控制基础与最优化)

**核心问题：** 整段质心轨迹和接触力怎么规划，MPC 在线怎么做

**推荐做什么：**
- 用 CasADi 或 Crocoddyl 实现一个 centroidal MPC
- 在仿真里跑通一个双足行走 MPC

**推荐读什么：**
- Di Carlo et al., "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control"（IROS 2018，[DOI 10.1109/IROS.2018.8594448](https://doi.org/10.1109/IROS.2018.8594448)）— 凸 MPC 的代表作（四足）
- Li & Nguyen, "Force-and-moment-based Model Predictive Control for Achieving Highly Dynamic Locomotion on Bipedal Robots"（[arXiv:2104.00065](https://arxiv.org/abs/2104.00065)）— 同一思路用到双足
- [Trajectory Optimization](../wiki/methods/trajectory-optimization.md)
- [Model Predictive Control (MPC)](../wiki/methods/model-predictive-control.md)
- [MPC 调参指南](../wiki/queries/mpc-tuning-guide.md)
- [MPC 求解器选型](../wiki/queries/mpc-solver-selection.md)

**学完输出什么：**
- 能实现一个简化版的 centroidal MPC
- 能解释预测时域、代价函数设计、约束处理的思路

**自测题：**
- 给一个 MPC 跑不稳的现象（例如步态发抖），你的第一手排查顺序是什么？
- Trajectory Optimization 和 MPC 的关键区别是什么？为什么人形里这两个名词经常混用？
- Convex MPC 和 Nonlinear MPC 各适合什么任务？接触切换怎么处理？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  Bug[MPC 步态发抖] --> R1[1 参考轨迹是否抖]
  R1 --> R2[2 求解器是否收敛 / warm-start]
  R2 --> R3[3 频率 vs 求解延迟 / one-step delay]
  R3 --> R4["权重<br/>$$\Delta u$$ 过小"]
  R4 --> R5[5 接触切换约束突变 / 摩擦锥过紧]
  R5 --> R6[6 状态估计噪声与延迟]
  Mode{选型} --> Convex[Convex MPC：快、定 schedule 平地走]
  Mode --> NL[Nonlinear MPC：跑跳 / 复杂地形 / 接触优化]
```

<ol>
<li><strong>MPC 发抖排查顺序：</strong> 由外到内——① 参考是否本身抖（上游 footstep / CoM 轨迹不连续）；② 求解器是否真收敛 / 触迭代上限、有无 warm-start；③ 时序：控制频率、求解延迟、是否补偿 one-step delay；④ 权重：跟踪过硬而平滑 / 正则过软导致控制量高频震荡，加 \(\Delta u\) 惩罚；⑤ 模型 / 约束：接触切换处约束突变、摩擦锥 / ZMP 约束过紧；⑥ 状态估计噪声 / 延迟引入反馈抖动。</li>
<li><strong>TrajOpt 与 MPC 区别：</strong> Trajectory Optimization 多为离线、对整段时域一次求一条最优轨迹（可全身动力学、长时域、初值敏感）；MPC 在线滚动——每周期解短时域 OCP、只执行第一步再重规划（receding horizon），靠反馈抗扰。人形里常混用，是因为 MPC 内核每步解的正是一个小型 trajectory optimization，数学形式（OCP）相同，区别仅在"离线一次 vs 在线滚动 + 是否实时"。</li>
<li><strong>Convex vs Nonlinear MPC：</strong> Convex MPC（线性 / 凸化模型 + 凸约束）求解快、确定性，适合周期性平地行走与高频实时，接触切换靠预先给定的 contact schedule、接触力受摩擦锥线性约束；Nonlinear MPC（全 / 非线性动力学）适合跑跳、复杂地形、需同时优化接触力与姿态，接触切换可用预定时序或互补约束 / 相位优化，代价是非凸、慢、初值敏感。</li>
</ol>
</details>

---

### L4.4 TSID / Whole-Body Control

> **场景隐喻：** MPC 已经告诉你"CoM 要在哪里、足端要到哪里、躯干姿态怎么变"——但人形 25 个关节里，谁先动谁后动？谁让位给安全约束？WBC 是这个仲裁器，每个控制周期都解一个 QP / HQP 来分配每个关节的力矩。

> **上一层的局限：** L4.3 的 MPC 输出的是 CoM / 接触力 / 末端任务参考，**不直接告诉你每个关节出多少力矩**。WBC 就是把上层规划"落到下层执行"的最后一步。

#### 英文缩写速查（L4.4）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TSID | Task-Space Inverse Dynamics | 在动力学与接触约束下求 \(\tau,f\) 的任务空间框架。 |
| WBC | Whole-Body Control | 全身多任务、多约束的实时力矩分配。 |
| HQP | Hierarchical Quadratic Programming | 严格任务优先级的分层 QP。 |
| QP | Quadratic Programming | 加权 WBC 的凸优化内核。 |
| ID | Inverse Dynamics | 给定 \(\ddot q\) 求 \(\tau\)；WBC 等式约束的一部分。 |
| IC | Impedance Control | 力–运动关系整形；接触安全常高优先级。 |

**前置知识**　有 L2 动力学和 L3 约束优化的基础即可跟踪给定参考。用 MPC 在线更新参考时再接 [L4.3 Trajectory Optimization / MPC](#l43-trajectory-optimization--mpc)。

**核心问题：** 上层规划出来的参考轨迹，怎么变成每个关节该出的力

**推荐做什么：**
- 用 TSID 库实现一个全身任务控制器
- 同时处理躯干稳住、足端跟踪、接触约束

**推荐读什么：**
- Del Prete et al., "Prioritized motion-force control of constrained fully-actuated robots"
- [TSID](../wiki/concepts/tsid.md)
- [TSID Formulation](../wiki/formalizations/tsid-formulation.md)
- [Whole-Body Control](../wiki/concepts/whole-body-control.md)
- [WBC 实现指南](../wiki/queries/wbc-implementation-guide.md)
- [WBC 调参指南](../wiki/queries/wbc-tuning-guide.md)

**学完输出什么：**
- 能用 TSID 框架实现一个多层优先级 WBC
- 能解释任务空间目标怎么映射到关节力矩

**自测题：**
- TSID 的 QP 里典型有哪些约束（等式 / 不等式各写 2 条）？目标函数通常长什么样？
- 当上层 MPC 输出的 CoM 参考与 WBC 的接触约束冲突时，会发生什么？怎么用任务优先级处理？
- 阻抗控制为什么常常放在 WBC 任务里的较高优先级层？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  MPCout[MPC：CoM / 接触力 / 末端参考] --> WBC[TSID / WBC QP]
  WBC --> Hard[硬约束：动力学 + 接触零加速度 + 摩擦锥]
  WBC --> Soft[软任务：CoM / 足端 / 姿态跟踪]
  Conflict[CoM 参考 vs 接触冲突?] --> Prio[接触 / 动力学最高优先级]
  Prio --> Null[在零空间内尽量跟踪 CoM]
  ImpZ[阻抗任务常置高优先级] --> Safe[保证接触力整形与安全]
```

<ol>
<li><strong>TSID 的 QP 约束与目标：</strong> 等式如：① 浮动基动力学一致性 \(M\ddot q + h = S^\top \tau + J_c^\top f\)；② 刚性接触零加速度 \(J_c\ddot q + \dot J_c\dot q = 0\)。不等式如：① 接触力落在摩擦锥内；② 关节力矩 / 位置 / 速度限位（或 ZMP 在支撑多边形内）。目标函数通常是各任务加权二次跟踪误差之和 \(\sum_i w_i\lVert J_i\ddot q + \dot J_i\dot q - \ddot x_i^{\mathrm{des}}\rVert^2\)（CoM、足端、躯干姿态、姿势正则）加上对 \(\tau,f\) 的正则。</li>
<li><strong>CoM 参考与接触约束冲突：</strong> 若接触 / 动力学一致性设为硬约束，WBC 会优先保接触可行，CoM 参考只被"尽量"跟踪，出现稳态误差或被裁剪。处理：用任务优先级——接触 / 动力学放最高（硬约束），CoM 跟踪放较低优先级软任务、在不违反接触的零空间内最优逼近；HQP 严格分层，加权 QP 用大权重近似分层；必要时上层 MPC 据反馈调整参考。</li>
<li><strong>阻抗为何常居高优先级：</strong> 阻抗 / 柔顺直接关系接触稳定与交互安全。若被低优先级位置任务覆盖，易导致接触力失稳、刚性碰撞或接触跳变；把接触 / 末端的阻抗行为放在较高层，可保证无论下层如何优化姿态，接触力始终被良好整形，从而安全、柔顺地与环境交互。</li>
</ol>
</details>

<a id="module-m05"></a>

### M05 规划与传统运控

- **准备**　先在 CPU 上用[共用样例](../examples/roadmap/README.md)核对质心参考和支撑区。理想状态下可直接开始，带噪闭环接 [M03](#module-m03)。关节级验证另需带接触的双足模型。用[运动规划与轨迹生成](depth-motion-planning.md#lab-n2)分开验收路径无碰撞与轨迹可跟踪。
- **动手**　按[落脚与触地练习](depth-classical-control.md#lab-d05)生成双支撑、单支撑、双支撑三段参考。把同一摆动足路径按两套时长执行，先给全身控制器固定参考，再接在线规划。检查足端净空、支撑足速度、摩擦约束、关节限位和力矩。
- **验收**　T3 交落脚误差、触地时差、质心误差和约束残差。分别制造不可行约束和求解超时，记录求解器状态与回退。若用简化倒立摆，只报告模型能测的量。将通过的基线交给 [M08](#module-m08)。
- **独立实现与对照**　在[平面步行模型](../examples/roadmap/walk.py)中用质心位置和速度算[发散分量](../wiki/concepts/capture-point-dcm.md)，自己写从发散分量误差到零力矩点的反馈，并把指令投影到支撑区。固定落脚点和支撑时序，对照只跟随预设零力矩点的版本。施加相同的前向推扰，增大扰动后反馈还能把换脚时的误差压回容差内吗？

---

## L5 强化学习与模仿学习

**学完 M01 就能做 M06 的数据切分和行为克隆。** 准备好 M04 与 M06 后，再按 L5.1–L5.2 训练 M07 的步态策略。需要把策略接到 MPC 或 WBC 时，再补 L4 的规划与约束。

> **场景隐喻：** L4 是"我已经知道物理 + 知道目标"去算控制律；L5 反过来——让机器人**自己试出来**（RL）或**模仿人学出来**（IL）一个策略。

> **上一层的局限：** L4 的传统控制需要准确建模 + 显式目标函数；对接触切换密集、目标难写成代价函数的任务（跑、跳、复杂地形、操作），开发周期长。RL / IL 用数据补这一段——但不能替代 L4 的结构理解，否则你只会调超参数。

这一阶段最容易踩的坑，是把 RL / IL 当成“跳过建模”的捷径。更稳的学习方式是：
- 把 RL / IL 看成**能力扩展层**，不是替代所有控制结构的万能钥匙
- 始终追问：这个策略学到的是高层决策、低层 tracking，还是把两者混在一起了
- 遇到 sim2real、接触切换、可解释性问题时，回到 L4 的模型与约束视角重新审题

<a id="module-m06"></a>

### M06 数据与机器学习

- **准备**　CPU 上用现成的观测与专家动作配对轨迹练[行为克隆](../wiki/methods/behavior-cloning.md)。按原始轨迹或采集会话划分训练、验证和测试集，再切时间窗、做增强。归一化统计只用训练集。在扩增前冻结源编号，运行[切分泄漏检查](depth-embodied-data.md#lab-d34)。
- **动手**　先训练线性回归，再用小型多层感知机对照。画训练与验证损失曲线，用验证集选模型。故意把同一轨迹的增强副本放到测试集，确认程序能按来源 ID 报错。清理后在留出初态上闭环执行，再加入小偏移。
- **验收**　T2 提交切分清单、来源交集为空的检查和离线动作误差。T3 另报成功数、总回合数和首次偏离专家轨迹的时刻。低离线误差仍会伴随闭环漂移，回到[模仿学习](depth-imitation-learning.md)考虑补采失败附近的示范。
- **独立实现与对照**　有可查询的仿真专家时，从同一份行为克隆模型出发，按 [DAgger 原论文](../wiki/entities/paper-ross-dagger.md)写采样、补标和合并训练集的循环。对照组只追加专家自己走过的轨迹。固定新增标注数、网络和更新次数，在同一批留出初态上施加偏移，哪组能在规定时间内回到专家轨迹附近的容差带，恢复率高多少？

### L5.0 桥梁：从「路牌」到可跑代码的最小闭环

进入 PPO 调参之前，建议先用 **50 行量级脚本** 把 [MDP 五元组](../wiki/formalizations/mdp.md) 与仿真步进对齐——详见 [具身 RL 最小闭环](../wiki/concepts/embodied-rl-minimal-closed-loop.md)。

**策略直觉（岔路口比喻）**：智能体没有标准答案标注，只靠环境反馈迭代；「往右走胜率 501/1000」那块牌子就是 **策略** $\pi(a|s)$。围棋落子是**离散动作**；人形关节力矩/目标是**连续动作**——载体相同，动作空间不同。工程上策略多为神经网络，用 PPO/SAC 等梯度更新。

**MDP 与 POMDP**：

| 要素 | 具身含义 | 真机注意 |
|------|----------|----------|
| $S$ | 足以描述转移的环境状态，如基座与关节状态、接触条件 | 通常只能观测其中一部分 |
| $A$ | 力矩、关节目标、步态参数 | 多为连续向量 |
| $R$ | 前进、平衡、抓取成功、摔倒惩罚 | 塑造行为的关键杠杆 |
| $P$ | 仿真器或真机动力学 | PyBullet / MuJoCo / Isaac 各不同 |
| $\gamma$ | 远期奖励折扣 | 影响「短视」vs「长远」 |

在[部分可观测马尔可夫决策过程（POMDP）](../wiki/formalizations/pomdp.md)中，下一状态取决于当前状态与动作，但策略无法直接读取完整状态。写策略接口时给每个输入标明来源。

- **原始观测**来自 IMU、编码器或相机，记录单位、采样时刻和接收时刻。
- **状态估计**可以用观测历史和已执行动作推算基座速度等隐变量，误差与延迟按 [M03](#module-m03) 测量。
- **特权信息**如仿真真值速度和地面摩擦系数，可供教师策略、价值网络或评分器使用。导出部署策略时删除这些字段，检查只靠可用观测和估计量能否重放推理。

**PPO vs SAC 具身分工（入门速查）**：

| 算法 | 优先场景 | 核心机制 |
|------|----------|----------|
| [PPO](../wiki/methods/policy-optimization.md) | 四足/人形行走、大规模并行仿真 | Clip 限制策略更新幅度，训练稳 |
| [SAC](../wiki/comparisons/ppo-vs-sac.md) | 灵巧手、精细抓取、扰动敏感任务 | 最大熵正则，探索更充分 |

共同准则：**策略单次迭代不能跳变太大**，否则已学行为崩溃。稀疏奖励操作可叠 [HER](../wiki/methods/her.md)。

**最小闭环实验（推荐顺序）**：

1. [PyBullet](../wiki/entities/pybullet.md) KUKA 臂定点：手写 $S,A,R$ + `stepSimulation` 实现 $P$（先不接 RL）。
2. Gymnasium 玩具环境 + PPO，熟悉 on-policy API。
3. Isaac Lab 人形并行训练（见 L5.2）。

**无本地训练环境时的可选预习：** [Datawhale 动手学具身智能（Dive into Embodied AI）](../wiki/entities/course-datawhale-dive-into-embodied-ai.md) 提供浏览器仿真入口。先观察运动指令、关节控制和状态反馈，改变 PD 增益并记录响应，再回到上面的最小闭环实验，区分已有策略推理与自主训练。网页演示不替代 PPO 训练、Sim2Sim 回归或真机验收；进阶实战按算力和硬件条件选择四足、双臂或 SO-101 项目（课程仍处 Alpha 阶段）。

深蓝具身智能《具身智能基础》专栏第 4 篇对以上脉络有面向初学者的展开，与 L0–L4 的几何 / 控制主线互补，见 [专栏地图](../wiki/overview/shenlan-embodied-ai-fundamentals-series.md)。

<a id="l5-1-rl-basics"></a>

### L5.1 强化学习基础

> **场景隐喻：** 把机器人扔进仿真器，给它定一个奖励规则（"前进 +1，摔倒 -10"），让它反复试错——它能学出一个策略。L5.1 教你这套"试错训练"框架。

> **上一层的局限：** L4 方法都依赖精确动力学 + 显式目标；当模型不准、或目标难写成代价函数时，RL 用数据驱动绕开建模。

#### 英文缩写速查（L5.1）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 智能体与环境交互最大化累积奖励。 |
| MDP | Markov Decision Process | RL 的标准序贯决策形式化。 |
| PPO | Proximal Policy Optimization | clip 重要性比，稳定 on-policy 更新。 |
| SAC | Soft Actor–Critic | 最大熵 off-policy；样本效率通常更高。 |
| PG | Policy Gradient | 直接优化策略参数的方法族。 |
| VF | Value Function | 估计状态或状态–动作的长期回报。 |
| TRPO | Trust Region Policy Optimization | 信赖域策略优化；PPO 的前身思想。 |

**前置知识**　阅读本节先了解 L2 动力学与 L3 优化的直觉。动手训练需具备 [M04](#module-m04) 与 [M06](#module-m06) 的基础。

**核心问题：** RL 怎么让人形机器人自己学会走路

**推荐做什么：**
- 先跑通 [具身 RL 最小闭环](../wiki/concepts/embodied-rl-minimal-closed-loop.md)：[PyBullet](../wiki/entities/pybullet.md) KUKA 定点任务，把 $S,A,R,P$ 与 `stepSimulation` 对齐（可用手写速度控制，不必先上 PPO）
- 用 PPO 在简单环境（gymnasium）里训一个策略；[Cartpole 问题](../wiki/concepts/cartpole.md) 对照 `CartPole-v1` 与 `Isaac-Cartpole-v0` 的动作/奖励/终止差异
- 理解 reward shaping、policy gradient、value function 的意义
- 对照 [MDP](../wiki/formalizations/mdp.md) 五元组，能说清自己环境里的 $S,A,R,P,\gamma$ 各是什么

> **动手试一试 · [5.1 去厨房，抄近路还是绕开水坑？](https://modernrobotics.ru/en/lessons/5-1-osnovy-rl.html#iterate)**
>
> 在 `Puddle` 这一步，两个机器人的奖励相同，折扣因子 γ 不同。点 `Compute both and send Ada` 看橙色路线。谁更愿意多走两步？试着用“有多看重以后的奖励”解释。

**推荐读什么：**
- [动手学强化学习（蘑菇书）](../wiki/entities/hands-on-rl-book.md) — 中文 RL 基础与 PPO/SAC 实践（[在线书](https://hrl.boyuai.com/) / [视频课](https://www.boyuai.com/elites/course/xVqhU42F5IDky94x)）
- Spinning Up (OpenAI)
- [Reinforcement Learning](../wiki/methods/reinforcement-learning.md)
- [Policy Optimization](../wiki/methods/policy-optimization.md)
- [PPO vs SAC](../wiki/comparisons/ppo-vs-sac.md)
- [POMDP](../wiki/formalizations/pomdp.md) — 真机部署前必读

**RL 主干概念链（Physical AI 视角只需吃透这一条）：**

```mermaid
flowchart LR
  MDP["MDP<br/>S · A · R · P · γ"] --> V["Value Function<br/>V(s) / Q(s,a)"]
  V --> PG["Policy Gradient<br/>∇ log π · Advantage"]
  PG --> AC["Actor-Critic<br/>actor 出动作 · critic 估值"]
  AC --> GAE["GAE<br/>λ 加权的 TD error"]
  GAE --> PPO["PPO<br/>ratio + clipping"]
```

PPO 一次迭代里要真正看懂的 8 个概念：**trajectory**（并行环境 rollout）→ **reward** → **TD error** \(\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)\) → **GAE** → **Advantage** \(\hat A_t\) → **ratio** \(r_t = \pi_\theta / \pi_{old}\) → **clipping** \(\mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)\) → **policy update**（多 epoch minibatch）。

| 概念 | Canonical paper | 站内卡片 |
|------|----------------|---------|
| PPO | [Proximal Policy Optimization Algorithms（arXiv:1707.06347）](https://arxiv.org/abs/1707.06347) | [PPO](../wiki/methods/ppo.md) |
| GAE | [High-Dimensional Continuous Control Using Generalized Advantage Estimation（arXiv:1506.02438）](https://arxiv.org/abs/1506.02438) | [GAE](../wiki/methods/gae.md) |

工程实现参考：[rsl_rl](https://github.com/leggedrobotics/rsl_rl)（legged_gym / Isaac Lab 人形与足式训练常用的 PPO 实现）。

**学完输出什么：**
- 能解释 PPO 的核心思路
- 能设计一个简单的 RL reward 并训练

**自测题：**
- 解释 PPO 的 clipping 机制为什么能避免 policy 更新过大；clip 阈值太大 / 太小分别会出什么问题？
- 同样数据量下 on-policy（PPO）和 off-policy（SAC）哪个样本效率高？为什么人形 RL 主流仍用 PPO？
- 给一个 reward 函数（前进项 + 平衡项 + 平滑项），如果机器人学到"小跳着前进"而不是"走路"，你会怎么改 reward？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  Jump[策略学到小跳前进?] --> C1[惩罚双脚同时离地 / 限制 air-time]
  C1 --> C2[惩罚 base 垂直速度 / CoM 起伏]
  C2 --> C3[奖励规整步态与接触时序]
  C3 --> C4[降低纯前进项 + 力矩平滑]
  C4 --> C5[AMP / motion prior 约束风格]
```

<ol>
<li><strong>PPO 的 clipping：</strong> 用重要性比 \(r=\pi_\theta/\pi_{\mathrm{old}}\)，目标取 \(\min\!\big(r\hat A,\ \mathrm{clip}(r,1-\epsilon,1+\epsilon)\hat A\big)\)。当一步更新让 \(r\) 偏离 1 过多时，clip 截断 advantage 增益，使越出信赖域的更新拿不到额外回报，从而抑制过大的策略跳变（近似信赖域）。\(\epsilon\) 太大：约束太松、更新过激、易崩；太小：更新太保守、收敛慢、样本利用率低。</li>
<li><strong>样本效率与为何仍用 PPO：</strong> 同数据量下 off-policy 的 SAC 更省样本（有 replay buffer 反复利用历史），on-policy 的 PPO 数据用完即弃。但人形 RL 主流仍用 PPO，因为大规模并行仿真（IsaacGym 上万环境）让样本"便宜"、瓶颈在 wall-clock 而非样本数，且 PPO 实现简单、超参鲁棒、与并行 on-policy 采样契合、训练稳定、易加 curriculum / DR。</li>
<li><strong>"小跳前进"如何改 reward：</strong> 多为 reward hack（前进得分未约束接触 / 腾空）。可：① 加同时双脚离地惩罚或限制 feet air-time、要求周期性单脚支撑；② 惩罚 base 垂直速度 / CoM 上下波动；③ 奖励规整步态（步频、足端轨迹、接触时序）；④ 调小纯前进项权重、加力矩 / 能量平滑惩罚抑制爆发弹跳；⑤ 用 AMP / motion prior 约束到"走"的风格。</li>
</ol>
</details>

---

<a id="l5-2-rl-locomotion"></a>

### L5.2 RL 在人形运动控制里的应用

> **场景隐喻：** 通用 RL 算法直接套到人形上往往学不会——需要给它"合适的奖励 / 观测 / 动作空间 + 一堆训练 trick"。L5.2 是把 L5.1 的玩具环境落到真人形 locomotion 的工程细节。

> **上一层的局限：** L5.1 让你在 [CartPole](../wiki/concepts/cartpole.md) 上跑通 PPO；人形 25 DOF + 浮动基的状态空间维度高几个量级，需要 reward shaping、curriculum、early termination、特权信息、teacher-student 等专门技巧。

#### 英文缩写速查（L5.2）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DR | Domain Randomization | 仿真随机化物理 / 传感参数以缩小 sim2real gap。 |
| PD | Proportional–Derivative | 底层关节位置跟踪；RL 常输出 PD 目标。 |
| AMP | Adversarial Motion Priors | 判别器约束策略接近 MoCap 风格。 |
| ET | Early Termination | 摔倒等提前结束 episode，节省训练。 |
| Priv. | Privileged Information | 仅仿真 teacher 可见的额外状态。 |
| T–S | Teacher–Student | 全观测 teacher 蒸馏受限观测 student。 |
| Loco | Locomotion | 移动 / 步行类运动技能。 |

**前置知识**　掌握 L5.1、M04 关节反馈和 M06 训练流程。改用部署观测时接 M03，选择 MPC/WBC 混合控制时再补 L4.3/4.4。

**核心问题：** 如何把观测、动作、奖励与并行训练组成 locomotion 闭环；何时需要 MPC/WBC，如何验证迁移

**推荐做什么：**
- 用 Isaac Lab 或 MuJoCo 训练一个人形行走策略；复现历史工作时再使用对应 Isaac Gym 版本
- 可选：对照 [rl-mpc-locomotion](../wiki/entities/rl-mpc-locomotion.md) 的 RL 调 MPC 权重与 [ReCo](../wiki/entities/paper-reco.md) 的 MPC 指挥低层 RL，标清两者的接口与四足实证边界

**推荐读什么：**
- [DeepMimic](../wiki/methods/deepmimic.md) 与 [AMP Reward](../wiki/methods/amp-reward.md) — 运动模仿/风格奖励分支（L5.3），不是 MPC/WBC 混合架构本身
- [legged_gym](../wiki/entities/legged-gym.md)
- [Isaac Gym / Isaac Lab](../wiki/entities/isaac-gym-isaac-lab.md)
- [WBC vs RL](../wiki/comparisons/wbc-vs-rl.md)
- [MPC vs RL](../wiki/comparisons/mpc-vs-rl.md)
- [Query：开源运动控制项目导航](../wiki/queries/open-source-motion-control-projects.md)

**PPO 在人形上的四个分支：**

```mermaid
flowchart TB
  PPO["PPO"] --> Loco["Locomotion RL<br/>速度跟踪 · 地形 curriculum"]
  PPO --> Mimic["Motion Imitation<br/>DeepMimic 式跟踪奖励（L5.3）"]
  PPO --> AMP["AMP<br/>task reward + style reward"]
  PPO --> S2R["Sim2Real<br/>DR · Teacher-Student（L6）"]
```

- 训练平台：[Isaac Lab](../wiki/entities/isaac-lab.md)（GPU 并行仿真 + RL 任务框架）；AMP 的奖励结构见 [AMP Reward](../wiki/methods/amp-reward.md)。

**学完输出什么：**
- 能在仿真里训练一个人形行走 RL 策略
- 能解释 RL 和 WBC 各自的优势和局限

**自测题：**
- 人形 RL 通常用 position / velocity / torque 中哪种 action space？为什么 IsaacLab 默认选这种？
- "Privileged information"（特权信息）在 teacher-student 中具体是什么？为什么 student 拿不到？
- AMP / DeepMimic 这类 motion prior 方法和纯 PPO 比，最大的工程优势是什么？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  Act[人形 RL action] --> Pos[关节目标位置 + 底层 PD]
  Pos --> Why[易训、平滑、对噪声鲁棒、sim2real 对齐增益]
  Teach[Teacher-Student] --> Priv[Teacher 用特权：摩擦 / 地形 / 真实参数]
  Priv --> Stud[Student 仅 IMU / 编码器 / 可选视觉]
  Stud --> Distill[蒸馏到可部署策略]
```

<ol>
<li><strong>action space 选择：</strong> 人形 RL 主流用 position（输出关节目标位置 / 相对默认姿态的偏移，交底层 PD 跟踪）。IsaacLab 默认这种，因为 PD 在高频跟踪、给策略一个低频平滑易学的接口，自带阻尼与稳定性、对网络输出噪声鲁棒，sim2real 时只要对齐 PD 增益即可；直接 torque 高频易抖、对延迟敏感，既难训也难迁移。</li>
<li><strong>特权信息：</strong> 指仿真可得、真机部署拿不到的精确量：真实地面摩擦 / 接触力、地形高度图、机器人质量 / 惯量、外力扰动、精确 base 速度等。teacher 用它训得又快又好；student 只能用真机可得的本体感（IMU、编码器、历史）加可选视觉，通过蒸馏 / 模仿 teacher 学到受限观测下的策略——因为部署时没有这些特权传感。</li>
<li><strong>motion prior 的工程优势：</strong> AMP / DeepMimic 用参考动作（MoCap）作先验，最大优势是免去手工设计复杂 reward——风格 / 自然度由对抗判别器或模仿误差自动提供，省掉大量 reward shaping 与调参，得到自然可迁移的步态；同时缩小探索空间、加速收敛、避免纯 PPO 学出的怪异 gait。</li>
</ol>
</details>

---

<a id="l5-3-imitation-learning"></a>

### L5.3 模仿学习

> **场景隐喻：** 与其让机器人反复试错，不如让它"看人怎么做"——MoCap、遥操作数据进来，机器人直接输出相似动作。

> **上一层的局限：** 纯 RL 在复杂动作（跳舞、操作、跑酷）上探索成本极高、reward 极难写。IL 用人类示范数据给一个**好起点**；但 IL 本身有 compounding error，通常要叠 RL 或 DAgger 才稳。

#### 英文缩写速查（L5.3）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 从专家轨迹学习策略。 |
| BC | Behavior Cloning | 监督学习 \(\pi(s)\approx a_{\mathrm{expert}}\)。 |
| DAgger | Dataset Aggregation | 在策略访问状态上请 expert 重新标注。 |
| MoCap | Motion Capture | 人体 / 物体运动捕捉数据。 |
| Retarget | Motion Retargeting | 将示范骨架映射到目标机器人。 |
| ASE | Adversarial Skill Embeddings | 可组合技能嵌入的 IL / RL 框架之一。 |
| Cov. Shift | Covariate Shift | 训练与部署状态分布不一致；BC 核心难点。 |

**按示范来源选择先修。**
- 已有同一机器人的观测与动作配对数据，掌握[监督学习基础](../wiki/concepts/deep-learning-foundations.md)后即可训练 BC。使用 DAgger 时，还需要能给策略实际访问的状态重新标注的专家。
- 若示范来自不同骨架，先做 [L5.4 的重定向](#l54-动作重定向)。用 RL 训练参考动作跟踪器时再接 [L5.1](#l5-1-rl-basics) 和 [L5.2](#l5-2-rl-locomotion)。

**核心问题：** 如何把示范转成闭环可执行的机器人动作

**推荐做什么：**
- 用 MoCap 数据做 motion retargeting（展开见 [L5.4 动作重定向](#l54-动作重定向)）
- 尝试 Behavior Cloning + DAgger

> **动手试一试 · [1.2 机器人沿走廊行驶，走偏了怎么纠正？](https://modernrobotics.ru/en/lessons/1-2-dagger.html#curve)**
>
> 点数字画出两条曲线。灰线增加的是沿走廊中央行驶的示范，橙线增加的是机器人自己开、专家标出正确转向的记录。找两个标注量接近的点比较成功率。哪组数据教过机器人贴近墙时该怎么转？

**推荐读什么：**
- "ASE: Adversarial Skill Embeddings"
- "DeepMimic"
- [Imitation Learning](../wiki/methods/imitation-learning.md)
- [Behavior Cloning](../wiki/methods/behavior-cloning.md)
- [DAgger](../wiki/methods/dagger.md)
- [Motion Retargeting](../wiki/concepts/motion-retargeting.md)

**模仿学习谱系（从监督到"参考动作 + 物理仿真 + RL"）：**

```mermaid
flowchart TB
  IL["Imitation Learning"] --> BC["Behavior Cloning<br/>监督回归专家动作"]
  BC --> DAg["DAgger<br/>在策略访问状态上补标注"]
  IL --> DM["DeepMimic<br/>reference motion + 物理仿真 + RL"]
  DM --> AMP["AMP<br/>判别器学 motion prior<br/>task reward + style reward"]
  DM --> BM["BeyondMimic<br/>规模化动作跟踪 → 引导扩散"]
  DM --> MK["MimicKit<br/>DeepMimic / AMP / ASE 统一代码底座"]
  AMP --> MK
  BC -. 生成式动作头 .-> Gen["L9 动作生成"]
```

| 方法 | 一句话抓重点 | Canonical paper | Project | Code | 站内卡片 |
|------|-------------|-----------------|---------|------|---------|
| **DeepMimic** | reference motion + physics simulation + RL：跟踪奖励让物理角色复现动捕 | [arXiv:1804.02717](https://arxiv.org/abs/1804.02717) | [项目页](https://xbpeng.github.io/projects/DeepMimic/) | [xbpeng/DeepMimic](https://github.com/xbpeng/DeepMimic) | [DeepMimic](../wiki/methods/deepmimic.md) |
| **AMP** | discriminator 学 motion prior，总奖励 = task reward + style reward，不再逐帧跟踪 | [arXiv:2104.02180](https://arxiv.org/abs/2104.02180) | [项目页](https://xbpeng.github.io/projects/AMP/) | [MimicKit · AMP](https://github.com/xbpeng/MimicKit/blob/main/docs/README_AMP.md) | [AMP Reward](../wiki/methods/amp-reward.md) · [AMP 谱系综述](../wiki/overview/humanoid-amp-motion-prior-survey.md) |
| **BeyondMimic** | 真机人形的规模化动作跟踪 + 用引导扩散组合技能 | [arXiv:2508.08241](https://arxiv.org/abs/2508.08241) | [项目页](https://beyondmimic.github.io/) | [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) | [BeyondMimic](../wiki/methods/beyondmimic.md) |
| **MimicKit** | Peng 团队的模块化运动模仿框架，一套代码跑多种算法 | [arXiv:2510.13794](https://arxiv.org/abs/2510.13794) | — | [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) | [MimicKit](../wiki/entities/mimickit.md) |
| **DAgger** | 交互式补标注，缓解 BC 的 compounding error | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | — | — | [DAgger](../wiki/methods/dagger.md) |

> AMP 官方项目页给出的代码入口是 DeepMimic / MimicKit 仓库，本路线以 MimicKit 中的 AMP 文档为代码链接。

**学完输出什么：**
- 能把一段 MoCap 数据迁移到人形机器人上
- 能解释 DAgger 为什么比纯 BC 更好

**自测题：**
- BC 的 compounding error 在数学上意味着什么（提示：状态分布漂移）？
- DAgger 为什么能缓解 compounding error？需要付出什么额外代价？
- Motion Retargeting 时，骨骼比例不同 + 关节限位不同分别会造成什么问题？工程上如何缓解？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  BC[BC 只在专家状态分布上训练] --> Drift[策略误差导致状态漂移]
  Drift --> O1["$$O(\epsilon T^2)$$"]
  DAg[DAgger] --> Roll[在策略访问状态上 roll-out]
  Roll --> Label[Expert 重新标注并聚合数据]
  Label --> O2["$$O(\epsilon T)$$"]
  Ret[Motion Retargeting] --> R1[比例不同：IK 匹配末端 / 接触]
  Ret --> R2[限位不同：裁剪 + 约束优化]
```

<ol>
<li><strong>BC 的 compounding error：</strong> 训练只见专家访问过的状态分布，部署时策略自身的小误差把它带到没见过的状态，误差沿时间累积（covariate shift / 状态分布漂移）。数学上若每步误差为 \(\epsilon\)，总误差随时域 \(T\) 呈 \(O(\epsilon T^2)\) 二次放大——一旦偏离，后续状态分布与训练分布失配，错误自我强化。</li>
<li><strong>DAgger 为何缓解、代价：</strong> DAgger 让策略在自己访问的状态上 roll-out，再请 expert 对这些状态标注正确动作并聚合进数据集迭代，使训练分布逐渐覆盖策略实际遭遇的状态，消除 covariate shift，把误差从 \(O(\epsilon T^2)\) 降到 \(O(\epsilon T)\)。代价：需要一个可随时查询的在线 expert 持续标注（成本高），且在真机上 roll-out 不成熟策略可能不安全。</li>
<li><strong>Motion Retargeting 的两类问题：</strong> 骨骼比例不同——照搬关节角会使末端（手 / 脚）错位、脚穿地 / 打滑，应按比例缩放并用 IK 匹配末端 / 接触关键点而非照抄关节角；关节限位不同——源动作可能超出物理限位致不可行 / 饱和，应裁剪 / 重映射到可行范围或在优化中加限位约束并重分配。工程上多用 IK + 优化的 retargeting（匹配 CoM / 脚接触 / 末端轨迹）并叠加接触与限位约束。</li>
</ol>
</details>

---

<a id="l54-动作重定向"></a>

### L5.4 动作重定向

> **场景隐喻：** 动捕里那具"人"和你的机器人不是同一副骨架——腿长比例不同、关节更少、限位更严。把人的关节角直接抄过去，机器人会脚滑、穿地、姿态扭曲。L5.4 就是这道"翻译闸"：把人的动作译成机器人**能执行**的参考轨迹。

> **上一层的局限：** L5.3 默认"示范数据已经是机器人能执行的动作"。现实里绝大部分示范来自人（动捕 / 单目视频 / 生成模型），必须先跨骨架映射成机器人参考轨迹，tracking 奖励与 BC 标签才有东西可对齐。这一步的误差会原样传给下游策略，并在 L6 的 sim2real 阶段被继续放大。

#### 英文缩写速查（L5.4）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Retarget | Motion Retargeting | 把人体 / 动物动作映射到目标机器人骨架。 |
| MoCap | Motion Capture | 最常见的参考动作来源。 |
| SMPL | Skinned Multi-Person Linear Model | 常用人体参数化模型；重定向的典型输入。 |
| IK | Inverse Kinematics | 用末端 / 关键点目标反解关节角。 |
| QP | Quadratic Programming | 把重定向写成带约束二次规划的常用求解形式。 |
| GMR | General Motion Retargeting | 关键点 IK + QP 的运动学重定向基线。 |
| NMR | Neural Motion Retargeting | 学习式整段映射，用仿真锚定的配对数据训练。 |
| WBT | Whole-Body Tracking | 重定向产物的下游消费者：全身跟踪训练。 |
| AMP | Adversarial Motion Prior | 用参考动作约束 RL 策略风格的判别式奖励。 |

**先修范围**　掌握 L1 的 FK / IK、SE(3) 和 L2 的浮动基与接触，就能做几何映射与轨迹检查。准备训练跟踪器时，再按 [L5.3](#l5-3-imitation-learning) 选择学习方法。

**核心问题：** 怎么把"人怎么动"翻译成"机器人跟得住"的参考轨迹

**推荐做什么：**
- 先做反例实验：取一段 [AMASS](../wiki/entities/amass.md) / [LAFAN1](../wiki/entities/lafan1-dataset.md) 动作，把人体关节角直接拷到人形 URDF 上播放，量一下脚滑、足底穿透与限位越界——建立"为什么不能不做重定向"的第一手直觉
- 跑通一条运动学基线：关键点 IK + QP（[GMR](../wiki/methods/motion-retargeting-gmr.md) 一类工具），把末端 / 脚接触当代价项、关节限位当硬约束
- 给产物加质量门禁：脚滑速度、穿透深度、关节速度 / 加速度尖峰、根轨迹漂移，先过滤再进训练集
- 用 [DeepMimic](../wiki/methods/deepmimic.md) 一类参考跟踪器验证单段轨迹，记录关节跟踪误差、足端滑移与失稳时刻。[AMP 奖励](../wiki/methods/amp-reward.md) 可用于学习动作风格，风格得分不能代替逐帧误差

**推荐读什么：**
- [Motion Retargeting](../wiki/concepts/motion-retargeting.md) — 概念主入口
- [Motion Retargeting Pipeline](../wiki/concepts/motion-retargeting-pipeline.md) — 采集 → 对齐 → 求解 → 筛选的端到端链路
- [Motion Retargeting Objective](../wiki/formalizations/motion-retargeting-objective.md) — 目标函数与约束的形式化
- [GMR vs NMR vs ReActor](../wiki/comparisons/gmr-vs-nmr-vs-reactor.md) — 三条路线选型
- [运动学可行与动力学可行](../wiki/concepts/kinematic-vs-dynamic-feasibility.md) — 本节最容易踩的认知坑
- [Motion Data Quality](../wiki/concepts/motion-data-quality.md)、[人形参考动作数据集对比](../wiki/comparisons/humanoid-reference-motion-datasets.md)
- 想继续深入：[纵深路线：动作重定向](depth-motion-retargeting.md)（Stage 0–6 完整谱系，含四足支线与轨迹编辑器工具链）

**学完输出什么：**
- 能把一段公开 MoCap 重定向到指定人形模型，并给出脚滑 / 穿透 / 限位的量化质量报告
- 能说清运动学优化、学习式映射、物理感知三条路线的取舍，并为"实时遥操作"与"离线批量造训练数据"分别选型
- 能把重定向产物喂进跟踪训练，并判断失败是数据问题还是策略问题

**自测题：**
- 重定向的目标函数通常由哪几项组成？其中哪些必须写成硬约束而不是罚项，为什么？
- 一段重定向结果"看起来很像人"，但跟踪策略怎么训都跟不住，可能的原因是什么？
- 实时全身遥操作 vs 离线批量生产 BFM 训练数据，两个场景分别该选哪类重定向路线？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  Src[人体参考: MoCap / 视频 / 生成] --> Align[骨架与坐标对齐]
  Align --> Opt[IK/QP: 姿态相似 + 末端接触 + 平滑]
  Opt --> Hard[硬约束: 关节限位 / 自碰 / 足底不穿地]
  Hard --> QC[质量门禁: 脚滑 / 穿透 / 速度尖峰 / 根漂移]
  QC --> Track[跟踪训练: DeepMimic / AMP / WBT]
  Track -->|跟不住则回修参考| Opt
```

<ol>
<li><strong>目标函数与硬约束：</strong> 典型形态是加权和——姿态相似项（关节角 / 关键点位置对齐）、末端与接触项（手脚位置、支撑足零滑移）、平衡项（CoM / ZMP 落在支撑域内）、平滑项（关节速度 / 加速度正则），再加关节限位与自碰。其中**关节限位、自碰、足底不穿地属于可行性约束，必须写成硬约束**：写成罚项时求解器会为了降低姿态误差而"买断"惩罚，产出一条物理上根本执行不了的参考，错误直接进训练集；而相似度、平滑度是偏好，适合当代价项加权取舍。</li>
<li><strong>"很像"却跟不住：</strong> 典型的<strong>运动学可行 ≠ 动力学可行</strong>。重定向只对齐了几何（关键点误差小），但没约束质量分布与接触力：机器人质量分布、执行器力矩 / 速度上限与人不同，参考里的加速度可能超出关节能力；支撑足接触时序被拉伸或存在毫米级穿透 / 脚滑，跟踪时接触力求解发散；根轨迹（基座高度 / 朝向）由源数据漂移带来，导致参考本身"站不住"。排查顺序：先量参考自身的物理指标（所需力矩、CoM/ZMP 是否出支撑域、足端滑移速度），再看跟踪策略的奖励与增益；用物理感知重定向（仿真内闭环）或在参考上做动力学后处理，比继续调 tracking 超参更对症。</li>
<li><strong>两个场景的选型：</strong> <strong>实时遥操作</strong>要毫秒级、单帧 / 滑窗输入、可随时换机型 → 选运动学优化路线（GMR 式 IK + QP，CPU 实时、无需训练），物理可行性交给下游 WBC / 跟踪策略兜底。<strong>离线批量造 BFM / WBT 训练数据</strong>没有实时预算但要求物理一致、规模大 → 选学习式整段映射（NMR 式，用仿真锚定的配对数据训练前向网络，吞吐高）或物理感知重定向（ReActor / SPIDER 式，在仿真里联合优化参考与跟踪策略），换来的是接触与自碰在数据阶段就被内生化，下游训练不用反复清洗。</li>
</ol>
</details>

<a id="module-m07"></a>

### M07 强化学习与动作跟踪

- **准备**　CPU 可先用[共用样例](../examples/roadmap/README.md)核对同条件比较流程。样例在平面质心模型上用行为克隆初始化，再用 PPO-Clip 训练线性残差策略。关节级步态与参考动作跟踪另做，可按算力增加并行环境。使用部署观测时接 [M03](#module-m03)。
- **动手**　平地步态用 PPO 训练速度跟踪，记录奖励项、终止条件和环境步数。动作跟踪另选一段参考，跨骨架时先重定向。输入相位或参考窗，定义逐帧关节与足端误差、跟踪奖励和终止条件，训练或微调后留出另一段测试。
- **验收**　按 [RL 运控对照](depth-rl-locomotion.md#lab-d15)分别交两份 T3 报告。步态报速度误差、跌倒和停稳时间，动作报相位对齐后的姿态误差、滑移与完成率。风格奖励高不能证明逐帧跟踪准确。保留提前中止的回合，交 [M08](#module-m08)复测。
- **独立实现与对照**　对照[平面模型的 PPO 实现](../examples/roadmap/walk.py)，自己写概率比和截断目标，用正负优势分别检查梯度方向。用投影前的采样动作计算概率比。固定采样策略和同一批数据，从相同参数做等轮更新，只切换是否截断。截断后，超出截断区间的样本占比一定更小吗？

---

## L6 综合实战

**带一条能在仿真中复跑的控制链来做迁移验证。** 从同一个站立或迈步任务出发，先查观测、时序和执行器，再决定是否需要重新训练。只有仿真条件也能在这里交付一份完整的回归报告。

### 英文缩写速查（L6）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Reality | 仿真训练策略部署到真机。 |
| SysID | System Identification | 辨识质量、摩擦、延迟等真实参数。 |
| DR | Domain Randomization | 训练期随机化以覆盖真机不确定性。 |
| T–S | Teacher–Student | 特权 teacher 蒸馏部署 student。 |
| Gap | Sim-to-Real Gap | 仿真与真机动力学 / 传感差异。 |
| Lat. | Actuator Latency | 执行器与通信延迟；RL 策略尤其敏感。 |

### 前置知识

具备 [M03 状态估计](#module-m03)与 M04 的 [L3 关节反馈](#policy-vs-low-level-controller)记录，能说清控制周期、观测来源、指令单位和限幅。再从下面两类基线中任选一项。

- [L4](#l4-人形运动控制主干) 的模型控制器，例如能跟踪站立参考的 WBC。
- [L5.2](#l5-2-rl-locomotion) 的行走策略，或其他能完成相同闭环任务的现成控制器或策略。

### 核心问题

- 把仿真真值换成部署时实际可用的估计量，表现会怎样变化？
- 加入延迟、噪声或执行器限制后，哪个因素最先导致失败？
- 指令过期或观测中断时，谁接管控制，何时允许恢复？

### 推荐做什么

1. **固定基线。** 保存模型版本、初态、指令序列、控制周期、随机种子和停止条件。预先约定跟踪误差、跌倒与超时的判据。
2. **一次只改一项。** 先用[L2 的观测对照](#observation-replay)核查时间戳，再改变摩擦、延迟或执行器限幅。比较成功回合数与总回合数，保留首次异常前后的日志。
3. **只在仿真中注入断流。** 检查过期指令是否被拒绝、系统是否按当前支撑条件进入预定的保护状态、未重新授权时是否保持保护。修复后用同一组输入复测。
4. **按方法选做。** 模型控制器可检查求解超时和约束冲突。学习策略可对比域随机化前后表现。若要组合 RL 与 WBC，再分别验证两侧并标明交接信号。

> **动手试一试 · [5.4 杯子更重和指令更晚，哪个影响更大？](https://modernrobotics.ru/en/lessons/5-4-perenos-iz-simulyatsii.html#probe)**
>
> 从黑圈出发，横着点几格只改延迟，竖着点几格只改杯子质量，再到自由模式看电机与摩擦的影响。记下成功率明显下降的一组条件。往下点 [Train both arms](https://modernrobotics.ru/en/lessons/5-4-perenos-iz-simulyatsii.html#compare)，看训练时随机改变参数，能否让机械臂在更多条件下稳稳端住杯子。

### 推荐读什么
- [Sim2Real](../wiki/concepts/sim2real.md)
- [System Identification](../wiki/concepts/system-identification.md)
- [Domain Randomization](../wiki/concepts/domain-randomization.md)
- [Sim2Real Checklist](../wiki/queries/sim2real-checklist.md)（含[快速部署检查](../wiki/queries/sim2real-checklist.md#快速部署检查)）
- [机器人策略调试手册](../wiki/queries/robot-policy-debug-playbook.md)

<a id="l6-sim2real-chain"></a>

### Sim2Real 主链：从仿真到真机的 10 个关卡

从仿真基线开始，先对齐观测、时序和执行器。有测量记录时可先做系统辨识，没有时注明假设的参数范围。实测前要单独通过保护与接管检查。

```mermaid
flowchart TB
  Sim["仿真基线"] --> Obs["观测对齐与噪声"]
  Obs --> Lat["延迟与控制周期"]
  Lat --> Act["执行器模型与限幅"]
  Act -. "有实测日志" .-> SID["系统辨识与留出验证"]
  Act --> Val["闭环验证与异常回退"]
  SID --> Val
  Val -. "需重新训练" .-> DR["域随机化"]
  DR --> Val
  DR -. "使用特权观测" .-> TS["教师策略蒸馏"]
  TS --> Val
  Val --> Reg["T3 仿真回归<br/>扰动对照或 Sim2Sim"]
  Reg -. "具备设备并通过保护与接管检查" .-> Real["T4 分级实测"]
  Real -. "失败复盘" .-> SID
```

**从仿真迁移到真机时，按下表逐项排查。**

| 来源 | 典型症状 | 排查入口 |
|------|---------|---------|
| **joint ordering** | 上电即抽搐 / 左右腿互换 | [Robot Joint Order Check Tool Online](https://imchong.github.io/Robot_Joint_Order_Check_Tool_Online/)：并排比较 URDF / MJCF 在 Isaac Gym、Isaac Lab、MuJoCo、ros2_control 等中的关节顺序 |
| **observation mismatch** | 观测维度 / 坐标系 / 单位 / 归一化与训练不一致 | [Robot Learning IO Board Online](https://imchong.github.io/Robot_Learning_IO_Board_Online/)：对照 SONIC / BeyondMimic 等项目训练态与部署态的观测输入、动作输出 · [人形策略观测输入](../wiki/concepts/humanoid-policy-observation-inputs.md) |
| **action scaling** | 动作幅度过大 / 过小，default pose 偏移 | 同上：对照参考项目的动作输出定义，核对 action scale、default joint pos |
| **control frequency** | 仿真 decimation 与真机控制周期不一致 | [控制与推理频率解耦](../wiki/concepts/control-inference-frequency-decoupling.md) |
| **latency** | 高频振荡、相位滞后 | [控制环延迟建模](../wiki/formalizations/control-loop-latency-modeling.md) |
| **motor model** | 力矩饱和、带宽不足、PD 行为与仿真不同 | [Actuator Network](../wiki/methods/actuator-network.md) · [System Identification](../wiki/concepts/system-identification.md) |
| **sensor noise** | IMU 漂移、编码器噪声导致抖动 | [Domain Randomization](../wiki/concepts/domain-randomization.md) · [State Estimation](../wiki/concepts/state-estimation.md) |
| **contact mismatch** | 打滑、落脚冲击与仿真不同 | [Contact Dynamics](../wiki/concepts/contact-dynamics.md) · Sim2Sim 交叉验证 |

- **Sim2Sim 先于 Sim2Real**：在 Isaac 训练、在 MuJoCo 回放验证，能在上真机前筛掉大部分顺序 / 缩放 / 频率类错误。在线演示：[Robot Learning Sim2Sim Online](https://imchong.github.io/Robot_Learning_Sim2Sim_Online/)（MuJoCo + ONNX 浏览器内推理）。
- **Teacher-Student**：特权信息 teacher → 部署观测 student，见 [Teacher-Student / DAgger 训练](../wiki/methods/teacher-student-dagger-training.md)。
- 系统化展开见 [Sim2Real 纵深路线](depth-sim2real.md)；部署侧的推理 / 通信 / 实时性见 [L12](#physical-ai-l12-deployment)。

### 学完输出什么

- **T3 仿真结业**　提交可复跑配置、基线与扰动或跨引擎对照、失败回放、修复复测结果和未实测项。只有软件环境时可在此结束。
- **T4 按设备实测**　有条件时依照 [Sim2Real 纵深](depth-sim2real.md)分步验证。目标板计时、台架驱动响应与整机接管分别记录，附保护条件、停止原因和恢复授权。只对实际测试的范围下结论。
- **完整路线的对照实验**　按[五级验收](#practice-evidence)标明证据，在两种控制器都支持的任务上统一观测、指令、限制和测试集。分别报告误差、失稳和时延，解释结果差异。

### 自测题（学完应能答出）
- 给定一个仿真训好的 PPO 策略，如何从以下五方面检查部署条件？
- Domain Randomization 范围选过大 / 过小分别会出什么问题？你怎么定 DR 边界？
- 执行器延迟在 sim2real 里为什么对 RL 策略的破坏性比对传统 MPC 更大？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

```mermaid
flowchart TD
  PPO[仿真训好的 PPO] --> S1[1 System ID]
  S1 --> S2[2 执行器：限幅 / 延迟 / 带宽]
  S2 --> S3[3 观测对齐：噪声 / 坐标系 / 滤波]
  S3 --> S4[4 训练注入延迟 + DR]
  S4 --> S5[5 安全上机：限速 / 急停 / fallback]
  DR[Domain Randomization] --> Big[过大：过保守或学不会]
  DR --> Small[过小：gap 仍在、上机即败]
  Big --> Tune[以 SysID 为中心逐步加宽 + 真机反馈]
  Small --> Tune
```

<ol>
<li><strong>PPO 部署前的五项检查</strong>
<ol>
<li><strong>System Identification：</strong>辨识真实质量 / 惯量、关节摩擦、PD 增益、力矩-电流曲线。</li>
<li><strong>执行器建模：</strong>加入力矩限幅、传动延迟 / 带宽、电机一阶滞后。</li>
<li><strong>观测对齐：</strong>传感器噪声 / 偏置 / 延迟、坐标系与单位、滤波与训练时一致。</li>
<li><strong>训练侧鲁棒化：</strong>先在仿真中验证扰动边界。若需要重训，再注入延迟、噪声或外扰并比较留出条件下的表现。</li>
<li><strong>安全与渐进上机：</strong>限位限速、力矩饱和、急停、吊装 / 逐步放权并备好 fallback 控制器。</li>
</ol>
</li>
<li><strong>DR 范围过大 / 过小：</strong> 太大——任务过难，策略学得过度保守（蹲低、慢动作）牺牲性能甚至学不会（信号被噪声淹没）；太小——覆盖不到真机参数，sim2real gap 仍大、上机即败（过拟合仿真）。定边界：以辨识值为中心、按硬件不确定度（传感 / 装配 / 磨损）设范围并逐步加宽（curriculum），用真机 / 留出验证反馈调，在仍能收敛的前提下尽量覆盖真实分布。</li>
<li><strong>执行器延迟为何对 RL 更致命：</strong> RL 策略是高带宽、对观测-动作时序拟合极紧的反应式映射，且常隐式假设零延迟；延迟引入相位滞后，把训练时学到的紧反馈变成震荡 / 正反馈，又不可解释、无显式相位裕度可调。传统 MPC / WBC 有显式模型，可把延迟纳入预测（time-delay model、Smith predictor）并有稳定裕度概念，相对更可控。</li>
</ol>
</details>

<a id="module-m08"></a>

### M08 迁移与部署

- **准备**　在 CPU 上带一条可复跑基线做[共用样例](../examples/roadmap/README.md)的故障回归。另为待部署实现冻结观测与动作样本，记录顺序、单位、归一化、限幅与版本。使用仿真数据时写清模拟参数。用[实时系统实验](depth-realtime-systems.md#lab-n3)区分响应时间与观测年龄，再核对接管和版本回退。
- **动手**　把激励轨迹按整段分为拟合与留出两组。做[系统辨识](../wiki/concepts/system-identification.md)时只用前者估计延迟或摩擦，在后者比较预测残差，标出激励不足以区分的参数。用固定输入逐项核对控制器编译前后或策略导出前后的输出，先查首个超差通道。
- **验收**　T3 按 [L12](#physical-ai-l12-deployment) 报告端到端时延与超期率，在仿真中注入超时，验证旧指令失效、接管、版本回退与重新授权。按 [Sim2Real 记录](depth-sim2real.md#lab-d23)交失败和修复复测。T4 选做，目标板、台架、整机分报。
- **独立实现与对照**　照[虚拟调度器](../examples/roadmap/realtime.py)写一个离线指令检查器，先只看本周期响应时间，再从采样时刻起算有效期，连两次发送之间保持的指令也检查。对同一串异步任务插入一次长计算，按毫秒统计。即使每次发送都赶上截止时间，执行端还可能沿用过期指令多久？

---

<a id="l7-出口从运动控制看整个机器人技术栈"></a>

## L7 出口：从运动控制看整个机器人技术栈

<a id="l7-system-overview"></a>

本层介绍感知、规划、操作等方向如何衔接运控。完成 M04 后即可并行做 [M09 视觉与操作](#module-m09)，先在固定基座上验证取放。

读到这里，你已经知道"控制盒子"在做什么。本节给出 [L−1 30 秒全景图](#30-秒看懂一台机器人在干嘛) 里其它三盒，以及当下 2024–2026 真正最活跃的几个方向。每块都不深入，只给：**它是什么 → 和运动控制怎么接 → 推荐 1 个入口页**。

### L7.1 感知层（Perception / SLAM / 状态估计）

#### 英文缩写速查（L7.1）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SE | State Estimation | 融合 IMU、编码器、视觉等估计位姿与速度。 |
| SLAM | Simultaneous Localization and Mapping | 未知环境中同时建图与定位。 |
| IMU | Inertial Measurement Unit | 惯性测量；高频本体运动感知。 |
| RGB-D | RGB + Depth | 彩色加深度相机；3D 感知常用输入。 |
| VO | Visual Odometry | 纯视觉估计相机 / 机体运动。 |
| SEM | Semantic Segmentation | 像素级语义；场景理解入口。 |

**它是什么**：让机器人从摄像头 / IMU / 雷达 / 编码器 / 力觉等传感器中估出"自身位姿 + 世界几何 + 物体属性"。核心子领域：
- **State Estimation**：融合 IMU + 编码器 + 视觉，估出机器人本体在世界里的 6D 位姿与速度。
- **SLAM**：同时建图 + 定位，让机器人在未知环境里也知道自己在哪。
- **3D 感知 / 物体识别 / 语义分割**：把 RGB-D / 点云变成"地上有个箱子、距我 0.5 m"。

**和运动控制怎么接**：
- 运动控制需要 **准确的本体状态**（关节角、躯干位姿、足端是否着地）。状态估计差一点，下游 WBC / MPC 全乱套。L4 的 TSID / WBC 实际上严重依赖一个低延迟的状态估计器。
- 真机 sim2real（L6）gap 一大半来自 **执行器模型不准** + **状态估计噪声**。

**入口页**：[State Estimation](../wiki/concepts/state-estimation.md) · [导航与 SLAM 自主栈](../wiki/overview/navigation-slam-autonomy-stack.md)

### L7.2 决策与规划层（Motion Planning / Task Planning）

#### 英文缩写速查（L7.2）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MP | Motion Planning | 几何或动力学约束下的路径 / 轨迹规划。 |
| RRT | Rapidly-exploring Random Tree | 采样规划；高维空间常用。 |
| CHOMP | Covariant Hamiltonian Optimization for Motion Planning | 轨迹优化类运动规划。 |
| HTN | Hierarchical Task Network | 分层任务分解规划。 |
| PDDL | Planning Domain Definition Language | 符号任务规划标准语言。 |
| FP | Footstep Planning | 足式机器人落点与步态时序规划。 |

**它是什么**：在感知建好的地图上，回答"先去哪、再去哪、用什么动作过去"。核心子领域：
- **Motion Planning** 可用 A* / RRT / RRT* 搜索路径，或用 CHOMP / TrajOpt 等优化轨迹。给路径安排时间后，还要检查速度、加速度和力矩限制。
- **Task Planning / HTN / PDDL**：把"把杯子放到桌上"分解成"接近 → 抓 → 移动 → 放"。
- **Footstep Planning** 为双足、四足等机器人选择落点与步态时序，检查支撑切换能否实现。

**和运动控制怎么接**：
- 规划层给 **参考轨迹**（足端位置、CoM 轨迹、关节目标），下游 L4 的 MPC / WBC 负责跟踪。
- L4.3 的轨迹优化是运动规划的一类方法。是否引入动力学约束、是否在线求解是两个独立选择。在 [M05](#module-m05) 缩短摆动时间，看看同一条无碰撞路径能否继续执行。

**入口页**：[Trajectory Optimization](../wiki/methods/trajectory-optimization.md) · [Locomotion 任务地图](../wiki/tasks/locomotion.md)

### L7.3 操作层（Manipulation / Grasping）

#### 英文缩写速查（L7.3）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| EE | End Effector | 末端执行器（手爪、工具等）。 |
| Grasp | Grasping | 抓取与稳定持握。 |
| CRM | Contact-Rich Manipulation | 接触丰富、力交互主导的操作。 |
| DP | Diffusion Policy | 扩散模型生成动作序列；多模态操作常用。 |
| ACT | Action Chunking with Transformers | 分块动作预测的模仿学习架构之一。 |
| WBC | Whole-Body Control | 操作任务底层仍常依赖全身力控。 |
| LoCo-Manip | Loco-Manipulation | 移动中同时操作（走 + 搬）。 |

**它是什么**：手 / 末端执行器与物体的精细交互，包括抓取、放置、装配、双臂协同、接触丰富的精细操作（拧螺丝、插拔）。

**和运动控制怎么接**：
- 操作和 locomotion 共享 **同一套阻抗控制 / WBC / 接触建模**基础。
- 现代 contact-rich manipulation 主流走 **模仿学习路线**（ACT / Diffusion Policy），但底层力控仍来自传统控制；这就是为什么 L4 的 WBC 在操作任务里也是基石。

**入口页**：[Manipulation 任务地图](../wiki/tasks/manipulation.md) · [接触丰富操作纵深路线](depth-contact-manipulation.md)

<a id="module-m09"></a>

### M09 视觉与操作

- **准备**　CPU 上用合成 [RGB-D 图像](../wiki/concepts/rgbd-camera-model.md)、标定板和固定基座机械臂。桌上放红蓝两件物体。用多视角标定相机内参与相机到基座的外参，留出未参与标定的视角。眼在手上时结合[手眼标定](../wiki/concepts/hand-eye-calibration.md)与曝光时刻的工具位姿。用[规划交接记录](depth-motion-planning.md#lab-n2)筛选接近点，再做[力觉与接触时序核验](depth-contact-manipulation.md#lab-d10)。
- **动手**　用目标像素与深度反投影求三维点，结合多个已知对应点估计物体位姿。依次变换到基座与工具坐标系。比较两种抓姿的可达性、碰撞余量和夹持稳定性，完成接近、抓取、提起、放置。
- **验收**　T3 报留出视角下的重投影误差、尺度和位姿误差。在仿真中分别引入深度单位错误、目标位置偏移与接触摩擦变化，用独立物体位姿核验是否真正提起和放入。将看错、够不到、抓不稳三类回放交给[接触操作](depth-contact-manipulation.md)。
- **独立实现与对照**　按[俯视相机样例](../examples/roadmap/calibration.py)固定内参与朝向，先假定深度尺度为一，只拟合平移，再自己用两个板高拟合尺度与相机高度。两版共用标定点，在相同留出点上比较插孔横向误差与台阶高差误差。只看一个高度的竖直残差，能区分尺度错和相机高度错吗？

<a id="l7-4-system-stack"></a>

### L7.4 系统与软件栈（ROS / 中间件 / 部署）

#### 英文缩写速查（L7.4）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ROS | Robot Operating System | 机器人节点、话题、服务中间件生态。 |
| RT | Real-Time Control | 毫秒级硬实时控制循环。 |
| CAN | Controller Area Network | 常见电机总线协议。 |
| EtherCAT | Ethernet for Control Automation Technology | 工业实时以太网；低延迟驱动。 |
| HAL | Hardware Abstraction Layer | 硬件抽象；统一仿真与真机接口。 |
| Gazebo | Gazebo Simulator | 经典 ROS 配套仿真器之一。 |

**它是什么**：把上述所有模块连起来跑在一台真机上需要的工程基础设施。
- **ROS / ROS2**：机器人最常用的消息中间件、节点抽象、launch 系统。
- **Real-time control loop**：低延迟（1–2 kHz）实时控制循环、与高层规划（10–100 Hz）之间的多速率通信。
- **仿真器**：MuJoCo / Isaac Sim / Gazebo / Drake，各有适用场景。
- **硬件抽象**：URDF / MJCF / 真实驱动器接口、CAN / EtherCAT。

**和运动控制怎么接**：
- L4 的 TSID / WBC 通常运行在 **实时进程**（1 kHz），上层 MPC 跑在 **非实时进程**（50–500 Hz），由 ROS2 / shared memory 通信。理解这层架构才能解释"为什么一个看似能跑的算法上真机就崩"。
- L6 的 sim2real 整链路依赖 URDF / 控制器 / 通信延迟的对齐。

**入口页**：[Pinocchio](../wiki/entities/pinocchio.md) · [Isaac Gym / Isaac Lab](../wiki/entities/isaac-gym-isaac-lab.md) · 策略导出到总线的完整部署链见 [L12 Deployment](#physical-ai-l12-deployment)

### L7.5 2024–2026 前沿地图（你会反复看到的关键词）

#### 英文缩写速查（L7.5）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision–Language–Action | 视觉–语言条件策略；如 RT-2、π0。 |
| WM | World Model | 学习环境动力学用于想象 rollout。 |
| E2E | End-to-End | 传感到动作的单网络，少分层。 |
| FM | Foundation Model | 大规模预训练后微调的通用模型。 |
| BFM | Behavior Foundation Model | 面向机器人行为的基础模型方向。 |
| HFM | Humanoid Foundation Model | 通用人形大模型 / 基础策略方向。 |
| LfWM | Learning from World Models | 在世界模型中训练或规划。 |
| Tactile | Tactile Sensing | 触觉；精细装配闭环常用。 |

近三年机器人 AI 正在快速重塑，下面这几个方向并行推进；它们不是替代 L4 的传统控制，而是 **在传统控制之上叠了一层"通用化 / 端到端"**：

| 方向 | 关键问题 | 代表工作 / 关键词 | 延伸阅读 |
|------|---------|----------------|-----------|
| **Humanoid Foundation Model** | 一个大模型驱动多种人形机器人 | GR00T (NVIDIA), Helix (Figure), Astribot | [Locomotion 任务地图](../wiki/tasks/locomotion.md) |
| **VLA（Vision-Language-Action）** | 用语言指令驱动机器人完成操作 | RT-2, OpenVLA, π0, Pi-0.5 | [Imitation Learning](../wiki/methods/imitation-learning.md) |
| **World Model for Robotics** | 让机器人在"想象的世界"里训练 | Dreamer-V3, UniSim, GAIA-1 | （扩展阅读） |
| **大规模 Teacher-Student**| 用特权 teacher 训 student，实现 sim2real | "Learning to Walk in Minutes"、ANYmal、Unitree 等 | [Sim2Real](../wiki/concepts/sim2real.md) |
| **AMP / Motion Prior** | 用对抗式损失把 MoCap 动作蒸馏到 RL 策略 | AMP, ASE, CALM, PHC | [模仿学习纵深路线](depth-imitation-learning.md) |
| **End-to-End Locomotion**| 视觉 + 本体观测 → 关节动作的端到端 RL | [Extreme Parkour](../wiki/entities/extreme-parkour.md), ANYmal Parkour, [DreamWaQ++](../wiki/entities/dreamwaq-plus.md) | [RL 纵深路线](depth-rl-locomotion.md) |
| **Whole-Body Loco-Manipulation** | 走着同时操作（搬箱子、推门）| HumanPlus, OmniH2O, OKAMI | [Manipulation 任务地图](../wiki/tasks/manipulation.md) |
| **LLM + RL 分层** | 语义/任务层大模型 + 底层 RL 力控执行 | 各类 VLA + 低层策略栈 | [VLA](../wiki/methods/vla.md) · [具身 RL 最小闭环](../wiki/concepts/embodied-rl-minimal-closed-loop.md) |
| **Intrinsic reward 探索** | 无手工奖励时的自驱动预训练 | RND, DIAYN 等 | [Intrinsic reward 预训练](../wiki/overview/bfm-category-03-intrinsic-reward-pretraining.md) |
| **Tactile / 力觉闭环** | 高频触觉反馈用于精细装配 | DIGIT, GelSight 系列 | （扩展阅读） |

> 这一节不展开任何一个方向——它们随便一个都够再开一条主线。读到这里，你已经能 **听懂每一条** 在解决什么问题，这就是 L7 的目的。

> 其中 **VLA / Humanoid Foundation Model / World Model** 三个方向，在 [L8–L11](#physical-ai-l8-transformer) 按 Physical AI pipeline 拆成可学习的层；部署落地在 [L12](#physical-ai-l12-deployment)。

### 学完这条路线，你能做到的事

回到 L−1 的"三种读者"视角：

- **外行**：能在饭桌上说出"人形机器人为什么走起来这么难"、"VLA 和 PPO 是不同层的东西"、"sim2real gap 主要来自哪里"。
- **想入行**　能展示一个可复跑的运控项目，说明观测与动作如何对齐、哪次扰动导致失败，以及如何验证修复。
- **资深从业者**：把零散经验串成一条心智索引，知道每个新论文该挂在 L0–L12 的哪里、和你已知方法的对接点是哪里。

---

## L8 Transformer 与表征：从 token 到 VLM

<a id="physical-ai-l8-transformer"></a>

L8–L11 扩展到具身模型。做 [M10](#module-m10) 时带上 M06 的训练记录与 M09 的取放场景。只做运控部署时，从 L6 直接进入 [L12](#physical-ai-l12-deployment)。

> **场景隐喻：** 图像、语言、关节角原本是三种"语言"。Transformer 先把它们都翻译成同一种"单词"（token），再让每个单词去查询其它单词和自己有多相关。

> **上一层的局限：** L5–L6 的策略多是 MLP，输入是固定维度的本体状态向量。一旦输入里加入相机图像、语言指令、多帧历史，就需要一种能把不同模态变成同一种序列、并让它们互相"查询"的结构。

### 英文缩写速查（L8）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Token | Token | 序列中的一个单元：一个图像 patch、一个子词或一个状态向量。 |
| QKV | Query / Key / Value | 注意力的三组投影：用 Q 去匹配 K，按匹配度加权 V。 |
| MHA | Multi-Head Attention | 多组 QKV 并行，各自关注不同关系后拼接。 |
| ViT | Vision Transformer | 把图像切成 patch 当 token 送入 Transformer。 |
| VLM | Vision-Language Model | 视觉编码器 + 语言模型；VLA 的"理解"骨干。 |
| MLP | Multi-Layer Perceptron | Transformer block 中注意力之后的逐 token 前馈层。 |

### 前置知识
- [深度学习基础](../wiki/concepts/deep-learning-foundations.md)中的 MLP、损失函数与梯度下降，可用 L5 的行为克隆练习验证
- 线性代数：矩阵乘法、softmax

### 核心结构

```mermaid
flowchart TB
  Img["Image"] --> Patch["Patch → Visual Token"]
  Lang["Language"] --> Txt["Text Token"]
  State["Robot State"] --> Emb["Embedding"]
  Patch --> TF["Transformer<br/>Self / Cross-Attention · MLP · Residual"]
  Txt --> TF
  Emb --> TF
  TF --> Out["上下文表征<br/>→ L9 动作头"]
```

一个 Transformer block：`x → LayerNorm → Multi-Head Attention → +x（residual）→ LayerNorm → MLP → +x（residual）`，其中注意力为 \(\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V\)。

### 只需要真正理解以下内容

**不要求读完整篇论文。** 只需要真正理解：

- **token / embedding**：任何输入先变成一串向量
- **QKV 与 attention matrix**：矩阵第 \(i\) 行 = 第 \(i\) 个 token 对所有 token 的关注权重
- **self-attention vs cross-attention**：同一序列内互看 vs 一个序列（如动作 token）去查询另一个序列（如 VLM token）
- **multi-head attention**、**residual**、**MLP**、**transformer block**
- **ViT**：图像 patch 当 token；**VLM**：视觉 token 接入语言模型

### 推荐读什么
- Canonical paper：[Attention Is All You Need（arXiv:1706.03762）](https://arxiv.org/abs/1706.03762) · 站内卡片 [论文页](../wiki/entities/paper-attention-is-all-you-need.md)
- [Transformer](../wiki/concepts/transformer.md) · [Multi-Head Attention](../wiki/concepts/multi-head-attention.md) · [跨模态注意力](../wiki/formalizations/cross-modal-attention.md)
- [Vision Transformer](../wiki/concepts/vision-transformer.md)（canonical：[An Image is Worth 16x16 Words（arXiv:2010.11929）](https://arxiv.org/abs/2010.11929)）
- VLM：[PaliGemma](../wiki/entities/paper-rcl-2407-07726-paligemma-a-versatile-3b-vlm-for-transfer.md)（π0 的 VLM 骨干）· [VLM / VLA / World Model 分类对照](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md)
- 多模态怎么变 token：[VLA Tokenization](../wiki/formalizations/vla-tokenization.md)
- 想系统选骨干：[模型架构纵深路线](depth-model-architecture.md)

### 学完输出什么
- 能用 ≤ 30 行 NumPy / PyTorch 手写单头 attention，并解释 attention matrix 每一行的含义
- 能画出"图像 + 语言 + 状态 → token → Transformer"的数据流，说清每种 token 从哪来

### 自测题（学完应能答出）
- self-attention 与 cross-attention 的 Q、K、V 分别来自哪里？VLA 的动作头为什么常用 cross-attention 读 VLM？
- 为什么 attention 分数要除以 \(\sqrt{d_k}\)？
- 机器人状态（关节角、IMU）通常怎么变成 token？和图像 patch token 有何不同？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

<ol>
<li><strong>self vs cross：</strong> self-attention 的 Q、K、V 都来自同一序列；cross-attention 的 Q 来自一个序列（如带噪动作 token），K、V 来自另一个序列（如 VLM 输出 token）。动作头用 cross-attention 读 VLM，可以让动作生成网络保持较小、单独高频运行，同时按需"查询"语义与视觉信息。</li>
<li><strong>除以 \(\sqrt{d_k}\)：</strong> 点积的方差随维度 \(d_k\) 增长，不缩放时 softmax 容易饱和成近似 one-hot，梯度变小、训练不稳定。</li>
<li><strong>状态 token：</strong> 通常用一个小 MLP / 线性层把整段本体状态（或每个关节）投影成与其它 token 同维的 embedding；它没有空间 patch 结构，维度低、频率高，常作为动作头的直接条件输入。</li>
</ol>
</details>

---

## L9 动作生成：Action Chunk · Diffusion · Flow Matching · DiT

<a id="physical-ai-l9-action-generation"></a>

> **场景隐喻：** 与其每一步都问"下一步做什么"，不如一次规划接下来半秒的整段动作，再按节拍执行。

> **上一层的局限：** L8 给了一个能同时理解图像、语言、状态的表征，但"怎么从表征出动作"还没解决。当 L5.3 的行为克隆用均方误差（MSE）回归单个动作时，同一场景下左右绕行的示范可能被平均成朝向障碍的动作。能区分绕行方向的条件输入可以缓解这个问题。单步输出还需考虑推理延迟。

### 英文缩写速查（L9）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BC | Behavior Cloning | 监督回归专家动作；动作生成的起点。 |
| DP | Diffusion Policy | 用去噪扩散生成一段动作序列。 |
| FM | Flow Matching | 学速度场，把噪声沿 ODE 积分到动作。 |
| DiT | Diffusion Transformer | 用 Transformer 做去噪 / 速度场网络。 |
| ACT | Action Chunking with Transformers | 一次预测 H 步动作的模仿学习架构。 |
| H | Horizon | action chunk 的长度（一次输出多少步）。 |

### 先对比：传统 policy vs 现代 VLA 动作头

```mermaid
flowchart TB
  subgraph Old["传统 policy"]
    O1["observation"] --> A1["one action a_t"]
  end
  subgraph New["现代 VLA 动作头"]
    O2["image + language + state"] --> AC["action chunk<br/>a_t, a_t+1, …, a_t+H"]
  end
```

### Diffusion Policy：去噪出一段动作

```mermaid
flowchart TB
  N["noisy action trajectory<br/>高斯噪声"] --> C["condition on observation<br/>图像 / 状态特征"]
  C --> D["iterative denoising<br/>K 步"]
  D --> S["action sequence"]
```

扩散模型可以表达多模态分布，联合生成一段动作。多步去噪需要计入推理时延。能否覆盖两种绕行方式、生成的动作能否安全执行，都要在闭环中验证。

> **动手试一试 · [1.5 绕开水壶，走几步再改主意？](https://modernrobotics.ru/en/lessons/1-5-diffusion-policy.html#lab)**
>
> 扩散策略一次生成 16 步动作。在 `Execution horizon` 这一步，水壶会移位。分别执行 1、8、16 步再重新规划。哪种容易左右反复，哪种来不及躲开？看有多少次既没碰壶，也没换边。

### Diffusion → Flow Matching → DiT：为什么适合机器人

- **Flow Matching**：回归所选概率路径的速度场，推理时沿 ODE 从噪声积分到动作；既可使用扩散路径，也可使用条件直线路径。条件路径直不保证学到的边缘轨迹也直，更不保证单步生成或一定快于扩散。π0 用 10 步是具体配方，延迟还取决于骨干、采样器、精度与硬件。
- **DiT**：把去噪网络从 U-Net 换成 Transformer。在机器人里，token 变成 action chunk 的各个时间步，观测条件通过 cross-attention / AdaLN 注入 → 可以直接接上 L8 的 VLM token。
- **Action Expert**：π0 的叫法——在 VLM 之外单独一套较小的 Transformer 权重，专门处理状态与带噪动作 token，用 flow matching 生成 action chunk；GR00T N1 的 DiT 动作头扮演同一角色（见 L10）。
- **Action Chunk 的代价**：预测长度不等于开环执行长度；通常只执行前缀再重规划。响应速度取决于执行前缀、观测时延与异步衔接，见 [滚动预测执行](../wiki/concepts/receding-horizon-policy-execution.md) 与 [Real-Time Chunking](../wiki/entities/paper-real-time-chunking.md)。

### 推荐读什么

| 概念 | Canonical paper | Project | Code | 站内卡片 |
|------|----------------|---------|------|---------|
| Diffusion Policy | [arXiv:2303.04137](https://arxiv.org/abs/2303.04137) | [项目页](https://diffusion-policy.cs.columbia.edu/) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) | [Diffusion Policy](../wiki/methods/diffusion-policy.md) |
| Action Chunking（ACT） | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) | — | [tonyzhaozh/act](https://github.com/tonyzhaozh/act) | [Action Chunking](../wiki/methods/action-chunking.md) |
| Flow Matching | [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) | — | — | [具身策略里的流匹配](../wiki/concepts/flow-matching-embodied-policy.md) |
| DiT | [arXiv:2212.09748](https://arxiv.org/abs/2212.09748) | — | [facebookresearch/DiT](https://github.com/facebookresearch/DiT) | [DiT 论文页](../wiki/entities/paper-dit-scalable-diffusion-transformers.md) · [Diffusion Transformer](../wiki/concepts/diffusion-transformer.md) |

- 系统展开：[扩散与流匹配策略纵深路线](depth-robotics-diffusion-dit-flow.md) · 课程：[MIT Flow Matching & Diffusion 2026](../wiki/overview/mit-flow-matching-diffusion-2026.md)

### 学完输出什么
- 在一个 2D 玩具任务（如 Push-T）跑通 Diffusion Policy，对比 H=1 与 H=16 的行为差异
- 用相同的左右绕行示范、观测和测试初态，对照 MSE-BC 与扩散或流匹配策略。报告左右绕行各自的成功次数、碰撞率和超时率，检查是否只学会一种走法。

### 自测题（学完应能答出）
- action chunk 带来了哪两个好处和一个代价？
- 比较 flow matching 与 DDPM 式策略的部署延迟时，除了采样步数还必须对齐哪些条件？
- DiT 动作头里，观测 / 语言条件可以通过哪些方式注入？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

<ol>
<li><strong>action chunk：</strong> 一次建模多步动作并缓冲执行，可让网络推理频率低于动作下发频率；但不保证消除 BC 的分布偏移。预测 H 步不代表全部开环执行，通常执行较短前缀再重规划；响应速度取决于前缀长度、观测时延与 chunk 衔接。</li>
<li><strong>flow matching 的延迟：</strong> 学速度场不等于单步生成，也不自动保证更快。应在相同硬件、精度和观测条件下，对齐骨干、采样器、网络求值次数、预测/执行 horizon 与成功率，再比较端到端延迟；条件直线路径也不保证边缘采样轨迹为直线。</li>
<li><strong>条件注入：</strong> 常见三种：cross-attention（动作 token 作为 Q 查询观测 / VLM token）、AdaLN（用条件向量调制 LayerNorm 的尺度和偏移，DiT 原论文做法）、直接把条件 token 拼进序列做 self-attention。</li>
</ol>
</details>

---

## L10 VLA / Foundation Policy：π 系列与 GR00T

<a id="physical-ai-l10-vla"></a>

> **场景隐喻：** 把 L8 的"眼睛 + 语言理解"和 L9 的"手上功夫"装进同一个大脑，再用许多机器人、许多任务的数据一起训练。

> **上一层的局限：** L9 的动作头只会"根据观测生成动作"，理解能力取决于前面的编码器；单任务 Diffusion Policy 换个任务就得重新采数据重训。VLA 把预训练 VLM（带互联网规模的语义知识）和动作头拼起来，用跨任务、跨机器人数据训练。

**这一层只跟踪少数代表体系：Physical Intelligence 的 π 系列与 NVIDIA 的 GR00T。** 其它 VLA 先过一遍 [Signal vs Noise](#physical-ai-signal-vs-noise) 再决定是否深入；全景见 [VLA 纵深路线](depth-vla.md)。

### 英文缩写速查（L10）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision–Language–Action | 视觉–语言条件下直接输出动作的模型。 |
| VLM | Vision-Language Model | VLA 的理解骨干（π0 用 PaliGemma，GR00T N1 用 Eagle-2）。 |
| System 2 / System 1 | Dual-System | 慢速语义推理 / 快速动作生成的双系统分工。 |
| DiT | Diffusion Transformer | GR00T N1 的动作头网络结构。 |
| FM | Flow Matching | π0 与 GR00T N1 共同的动作生成目标。 |
| WBC | Whole-Body Control | VLA 之下仍需要的低层全身控制。 |

### π 系列：同一架构上的演进

```mermaid
flowchart TB
  In["image + language + robot state"] --> VLM["VLM<br/>（PaliGemma 骨干）"]
  VLM --> AE["Action Expert<br/>Flow Matching"]
  AE --> AC["Action Chunk"]
```

```mermaid
flowchart LR
  P0["π0<br/>VLM + flow matching<br/>action expert"] --> P05["π0.5<br/>异构数据共训<br/>开放世界泛化"]
  P05 --> PL["后续 π 模型<br/>（如 π0.7）"]
```

- **π0**：确立"VLM + Action Expert + Flow Matching → Action Chunk"的骨架；动作 token 通过注意力读取 VLM token。
- **π0.5**：同一骨架上加入异构数据共训（多机器人、网页数据、高层语义子任务），先出语义子任务、再高频生成动作块，目标是开放环境泛化。
- **后续 π 模型**：继续在同一骨架上改数据对齐与提示方式（如 π0.7 的多模态提示）。**学习方式：每出一个新 π 模型，只问它改了骨架的哪一块。**

| 模型 | Paper | Project / Blog | Code | 站内卡片 |
|------|-------|---------------|------|---------|
| π0 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) | [pi.website/blog/pi0](https://www.pi.website/blog/pi0) | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | [π0](../wiki/entities/paper-pi0.md) |
| π0.5 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) | [pi.website/blog/pi05](https://www.pi.website/blog/pi05) | openpi（同上） | [π0.5](../wiki/entities/paper-pi05-open-world-vla.md) |
| π0.7 | [arXiv:2604.15483](https://arxiv.org/abs/2604.15483) | [pi.website/blog/pi07](https://www.pi.website/blog/pi07) | — | [π0.7](../wiki/methods/pi07-policy.md) |

### GR00T：System 2 / System 1 双系统

```mermaid
flowchart TB
  V["Vision"] --> VLM["VLM · System 2<br/>语义理解 / 推理"]
  L["Language"] --> VLM
  VLM --> R["representation<br/>（VLM 中间层 token）"]
  R -->|cross-attention| DiT["DiT · System 1<br/>Flow Matching 去噪"]
  S["Robot State"] --> DiT
  DiT --> AC["Action Chunk"]
```

- **System 2 ≈ reasoning / semantic understanding**：VLM 看图读指令，慢但懂语义。
- **System 1 ≈ fast motor action generation**：DiT 动作头以更高频率出 action chunk（GR00T N1 报告约 120 Hz）。
- **五个词的关系**：VLM 产出表征 → **DiT** 是动作头的网络结构 → **Cross Attention** 是 DiT 读 VLM 表征的方式 → **Flow Matching** 是 DiT 的训练 / 采样目标 → **Action Chunk** 是输出形式。
- **GR00T 不替代低层控制**：人形全身平衡仍交给低层控制器（如 [GR00T-WholeBodyControl](../wiki/entities/gr00t-wholebodycontrol.md)）——回到 [L3 的分层](#policy-vs-low-level-controller)。

| 条目 | Paper | Project | Code | Hugging Face | 站内卡片 |
|------|-------|---------|------|--------------|---------|
| GR00T N1 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) | [NVIDIA 研究页](https://research.nvidia.com/labs/lpr/publication/gr00tn1_2025/) | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | [nvidia/GR00T-N1-2B](https://huggingface.co/nvidia/GR00T-N1-2B) | [GR00T N1](../wiki/entities/paper-hrl-stack-34-gr00t-n1.md) · [Isaac GR00T 平台](../wiki/entities/isaac-gr00t.md) · [GR00T N1.5](../wiki/entities/paper-gr00t-n1-5.md) |

- 概念卡片：[VLA](../wiki/methods/vla.md) · [Foundation Policy](../wiki/concepts/foundation-policy.md)

> **动手试一试 · [3.7 杯子在移动，谁负责跟上它？](https://modernrobotics.ru/en/lessons/3-7-dvukhurovnevye-arkhitektury.html#chase)**
>
> 点 `Run both arms` 看两只手追红杯，再到 `Switch` 这一步看中途改口要蓝杯会怎样。右图里，哪一层决定抓哪个杯子，哪一层根据新画面修正方向？这个演示用程序模拟两层分工。

### 学完输出什么
- 能画出 π0 与 GR00T N1 的数据流，并指出二者在"VLM → 动作头"接口上的异同
- 有 GPU 时，用 openpi 或 Isaac-GR00T 的示例跑通一次离线推理，记录单次推理耗时

### 自测题（学完应能答出）
- π0 的 Action Expert 和 GR00T N1 的 DiT 分别怎么读取 VLM 的信息？
- 为什么 VLA 输出动作之后，人形上仍需要 WBC / PD 这一层？
- 一个新的 π 模型发布了，你用什么方法判断要不要深入学？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

<ol>
<li><strong>读取方式：</strong> π0 把 VLM 和 Action Expert 放在同一个 Transformer 序列里（两套权重），动作 token 通过注意力直接看 VLM token；GR00T N1 的 DiT 是独立网络，用 cross-attention 读 VLM 中间层输出的 token。两者都用 flow matching 生成 action chunk。</li>
<li><strong>仍需低层控制：</strong> VLA 通常输出关节/末端目标或动作块，仍需专用执行闭环处理平衡、接触与驱动限幅。学习型跟踪器（如约 50 Hz 的 SONIC）和模型式 WBC 的运行频率不同，动作块查询频率也不等于动作执行频率；是否满足部署要求要看整条链路，不能仅凭 VLA 的 Hz 数判断（见 L3、L4.4、L12）。</li>
<li><strong>判断新模型：</strong> 放回 π0 骨架（VLM / Action Expert / 数据 / 训练目标 / 推理方式）看它改了哪一块，再过 5 个 Signal-vs-Noise 问题；放不进骨架、也没有代码和 benchmark 的，先不深学。</li>
</ol>
</details>

<a id="module-m10"></a>

### M10 表征与指令动作

- **准备**　用 M09 的红蓝物体场景，采集同一初态下目标不同的两组指令与示范。CPU 上可用小图像、颜色词编码与小型网络。按 M06 隔离场景，记录图像时刻、动作单位与有效期。首次微调前先做[动作编码与反归一化往返](depth-vla.md#lab-d32)。
- **动手**　训练无语言输入的行为克隆基线与加入指令的条件策略。固定图像和本体观测，只替换目标词，检查选物是否改变。保持[动作块](../wiki/methods/action-chunking.md)预测长度不变，分别执行一步和多步后重规划。目标移动时丢弃过期的动作。
- **验收**　T3 对照选物准确率、放置成功率、响应时间和过期动作比例。若换词后结果不变，先查指令编码与数据偏差。把失败片段交给 [VLA 纵深](depth-vla.md)，大模型推理按算力选做。
- **独立实现与对照**　参考 [ACT 的时间集成](../wiki/entities/paper-act.md)，写一个按执行时刻索引的缓冲区。对同一时刻的有效关节位置预测，一版只取最新值，一版按预测年龄加权平均。两版使用同一策略、推理频率与过期规则，换指令时都清空缓存。集成能否减小相邻指令跳变且不增加跟踪移动目标的滞后？

---

## L11 World Model 与 Physical AI 平台

<a id="physical-ai-l11-world-model"></a>

> **场景隐喻：** 飞行员先在模拟器里飞几千小时。World Model 就是机器人的"可学习模拟器"：给定当前世界和一个动作，预测接下来会看到什么。

> **上一层的局限：** VLA 需要海量、多样、带动作标注的数据；真机采集贵、慢，很难覆盖长尾场景，每个 checkpoint 上真机评测也很贵。

### 英文缩写速查（L11）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 学习"状态 + 动作 → 未来"的环境模型。 |
| WFM | World Foundation Model | 大规模视频预训练、可被下游后训练的通用世界模型。 |
| SDG | Synthetic Data Generation | 由仿真或世界模型生成训练数据。 |
| WAM | World–Action Model | 同时预测世界变化与动作的模型。 |
| Sim | Simulation | 基于物理引擎的仿真（如 Isaac Sim）。 |

### 核心定义

```mermaid
flowchart LR
  S["current world state"] --> WM["World Model"]
  A["action"] --> WM
  WM --> F["predicted future<br/>视频帧 / 状态"]
```

- **World Model**：学习环境动力学；**World Foundation Model**：在大规模视频上预训练的通用世界模型；**Video World Model**：以视频帧为预测对象；**Synthetic Data**：仿真或世界模型生成的数据；**Physical AI Data**：带物理交互与动作标注的真实 / 合成数据。

### 客户为什么需要这一层

World Model 不是"最新 AI"标签，它解决的是 VLA 落地时的四个具体瓶颈：

1. **数据**：真机遥操作数据是瓶颈 → 用仿真 + 世界模型扩增（换光照、纹理、场景、视角）。
2. **评测**：每个 checkpoint 都上真机测太贵 → 先在仿真 / 世界模型里筛。
3. **长尾**：罕见失败场景难以在现实复现 → 合成出来训练和测试。
4. **规划**：部分方法用世界模型"想象"动作后果再选动作（见 [WAM 纵深路线](depth-wam.md)）。

> **动手试一试 · [7.1 世界模型能把推杯子的结果猜准多久？](https://modernrobotics.ru/en/lessons/7-1-world-models-dreamer.html#dream)**
>
> 画一条推杯子的路径，先用 0.2 m/s，再用 0.6 m/s。对照模拟桌面和模型预测，找出杯子位置开始明显偏离的时刻。回看训练记录，哪个速度超出了示范范围？

### 平台分工：每个模块在 pipeline 的哪一格

```mermaid
flowchart TB
  Cos["Cosmos<br/>World Foundation Model"] --> Data["synthetic / world data"]
  IS["Isaac Sim<br/>物理仿真 · 渲染"] --> Data
  IS --> IL["Isaac Lab<br/>robot learning（RL / IL）"]
  Data --> G["GR00T<br/>foundation robot policy"]
  IL --> G
  G --> J["Jetson<br/>边缘推理 · deployment"]
  J --> R["ROS2<br/>robot integration"]
```

> 这里用 NVIDIA 栈举例，是因为它在每一格都有公开组件；**每一格都有替代品**（仿真：MuJoCo / Genesis；训练：LeRobot；策略：openpi；边缘算力：其它开发板）。要学的是"格子"，不是产品。

### 推荐读什么

| 条目 | Paper | 官方 | Code | Hugging Face | 站内卡片 |
|------|-------|------|------|--------------|---------|
| Cosmos | [arXiv:2501.03575](https://arxiv.org/abs/2501.03575) | [nvidia.com/ai/cosmos](https://www.nvidia.com/en-us/ai/cosmos/) | [NVIDIA/Cosmos](https://github.com/NVIDIA/Cosmos) | [Cosmos-Predict2 集合](https://huggingface.co/collections/nvidia/cosmos-predict2) | [NVIDIA Cosmos](../wiki/entities/nvidia-cosmos.md) · [论文页](../wiki/entities/paper-sa-2501-03575-cosmos-world-foundation-model-platform-for-physi.md) |
| Isaac Lab | [arXiv:2511.04831](https://arxiv.org/abs/2511.04831) | [文档](https://isaac-sim.github.io/IsaacLab/) | [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab) | — | [Isaac Lab](../wiki/entities/isaac-lab.md) |
| Isaac Sim | — | [developer.nvidia.com/isaac/sim](https://developer.nvidia.com/isaac/sim) | — | — | [Isaac Sim](../wiki/entities/isaac-sim.md) |

- 世界模型概念：[世界模型功能分类](../wiki/concepts/functional-taxonomy-world-models.md) · [生成式世界模型](../wiki/methods/generative-world-models.md) · [World Action Models](../wiki/concepts/world-action-models.md)
- 数据侧：[Cosmos Transfer](../wiki/entities/cosmos-transfer.md) · [NVIDIA Physical AI 数据集](../wiki/entities/nvidia-physical-ai-datasets.md) · [具身数据纵深路线](depth-embodied-data.md) · [Real2Sim 纵深路线](depth-real2sim.md)

### 学完输出什么
- 能用一张图说明：一个 VLA 项目的数据从哪来（真机 / 仿真 / 世界模型 / 人类视频），各自解决什么问题
- 能区分"物理仿真器"和"视频世界模型"各自的优势与不可替代之处

### 自测题（学完应能答出）
- 物理仿真器（Isaac Sim / MuJoCo）和视频世界模型（Cosmos）在训练机器人时各有什么优势、各自的短板是什么？
- 用世界模型合成数据训练策略，最大的风险是什么？怎么缓解？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

<ol>
<li><strong>仿真器 vs 视频世界模型：</strong> 物理仿真器有显式物理、可交互、可并行 RL、能给出真值状态和接触力，但外观真实感和资产成本是短板；视频世界模型从真实视频学外观与常见物理现象，视觉真实感和场景多样性强，但物理一致性无保证、难以给出接触力等真值、推理成本高。常见做法是二者互补：仿真出结构和动作，世界模型做外观迁移与扩增。</li>
<li><strong>合成数据的风险：</strong> 生成的未来与真实物理不一致（物体穿透、质量不守恒），策略学到"模型里的物理"。缓解：用真实数据校准和混合配比、用物理仿真生成结构再用世界模型只改外观、在真机或高保真仿真上做最终评测。</li>
</ol>
</details>

<a id="module-m11"></a>

### M11 预测、决策与智能体

- **准备**　CPU 上复用 M09 的取放场景，用简单的物体运动模型或 M06 训练的小型预测器。用固定目标标识即可比较决策，若调用语言策略，再接 [M10](#module-m10)。
- **动手**　在同一初态下对同一候选动作记录预测与实际后果，再更换动作，检查预测是否随动作变化。固定观测、候选动作、决策周期与计算预算，比较按当前观测重规划和按预测结果重规划。两组都在途中移动目标。
- **验收**　T3 分开报告位姿预测误差、闭环成功率、重规划次数和超时。在仿真中延迟一次执行，检查即使预测准确，动作是否也会过期。把预测与执行的差异带到[世界动作模型](depth-wam.md)和[智能体机器人](depth-agentic-robotics.md)。
- **独立实现与对照**　从单步打分扩展到[模型预测控制](../wiki/methods/model-predictive-control.md)，自己写候选序列的多步推演和代价累计，每轮只执行选中序列的第一步。给预测器加入固定速度偏差，保持候选序列、代价权重和计算时限一致。延长预测时域后，抓取时与移动目标的距离是减小还是增大？单列超时回合。

---

## L12 Deployment：从训练好的策略到真机电机

<a id="physical-ai-l12-deployment"></a>

> **场景隐喻：** 模型训练完只是"菜谱写好了"；部署是要在固定节拍里准时把菜端上桌——晚一拍机器人就可能摔倒。

> **从 L6 直接进入**　先核对同一批输入在开发环境与部署环境中的输出，再测端到端时延。传统控制器走编译与求解路径，学习策略走导出与推理路径。两者都要检查超时、限幅与接管。

### 英文缩写速查（L12）

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ONNX | Open Neural Network Exchange | 跨框架的模型交换格式。 |
| ORT | ONNX Runtime | 跨平台 ONNX 推理引擎。 |
| TRT | TensorRT | NVIDIA GPU 上的推理优化与运行时。 |
| ROS 2 | Robot Operating System 2 | 机器人节点 / 话题 / 服务中间件。 |
| RT | Real-Time | 有确定时限的执行；PREEMPT_RT 是 Linux 实时补丁。 |
| CAN | Controller Area Network | 常见电机总线。 |
| EtherCAT | Ethernet for Control Automation Technology | 低延迟、强同步的工业实时以太网。 |

### 部署主链

```mermaid
flowchart TB
  P["trained policy<br/>PyTorch"] --> E["Policy Export"]
  E --> O["ONNX"]
  O --> RT["TensorRT / ONNX Runtime<br/>Jetson 或 x86 GPU"]
  RT --> N["ROS2 node<br/>观测组装 · 推理 · 动作后处理"]
  N --> C["robot controller<br/>ros2_control / 自研实时循环<br/>Real-Time Linux（PREEMPT_RT）"]
  K["模型控制器<br/>编译与求解"] --> C
  C --> V["仿真回放与超时验证"]
  C -. "通过保护检查后接入实物" .-> B["CAN / EtherCAT"]
  B --> D["Motor Driver<br/>PD / 电流环"]
  D --> M["Motor → Real Robot"]
```

### 关键工程概念

| 概念 | 是什么 | 为什么会让真机失败 |
|------|-------|------------------|
| **inference frequency** | 网络每秒推理几次 | 低于训练时的策略频率 → 动作变稀疏、行为变形 |
| **control frequency** | 低层控制循环频率 | 与仿真 decimation 不一致 → PD 行为和训练不同 |
| **latency** | 观测采集到力矩生效的总延迟 | 相位滞后 → 振荡（见 [L6 自测](#l6-综合实战)） |
| **jitter** | 周期时间的抖动 | 平均延迟正常但偶发超时，更难复现、更危险 |
| **observation delay** | 传感数据到达策略时已过时 | 训练时没建模 → 状态估计与实际不符 |
| **action delay** | 动作从输出到驱动器生效的延迟 | 总线排队、驱动器周期叠加 |
| **hardware synchronization** | 多驱动器 / 传感器在同一时刻采样与执行 | 各关节不同步 → 全身协调失真；EtherCAT 分布式时钟用于解决它 |

> **动手试一试 · 来得及抓吗？成功一次要花多少钱？**
>
> [8.6 延迟与可靠性](https://modernrobotics.ru/en/lessons/8-6-zaderzhki-realnoe-vremya.html#lab-queue) · 固定传送带速度，对比按顺序处理每帧（FIFO）和只取最新帧（Latest frame）的抓取误差。如果画面太旧，你会让夹爪继续、等待还是停下？
>
> [8.8 部署成本](https://modernrobotics.ru/en/lessons/8-8-ekonomika-vnedreniya.html#lab-calc) · 保持成功率和每次耗时不变，分别提高设备利用率、减少人工协助次数。分别记下改动前后完成一次任务的成本。哪种改法更省钱？

### 推荐读什么
- 导出与推理：[ONNX](../wiki/entities/onnx.md)（[onnx.ai](https://onnx.ai/)）· [ONNX Runtime](../wiki/entities/onnxruntime.md)（[onnxruntime.ai](https://onnxruntime.ai/)）· [TensorRT](../wiki/entities/tensorrt.md)（[官方](https://developer.nvidia.com/tensorrt)）· [推理引擎对比](../wiki/comparisons/onnxruntime-vs-mnn-vs-tensorrt.md)
- 中间件与控制器：[ROS2 基础](../wiki/concepts/ros2-basics.md)（[ROS 2 文档](https://docs.ros.org/en/rolling/)）· [ros2_control](../wiki/entities/ros2-control.md)（[control.ros.org](https://control.ros.org/)）· [实时控制中间件指南](../wiki/queries/real-time-control-middleware-guide.md) · [Perfetto](../wiki/entities/perfetto.md)（从应用切片和内核调度分辨偶发超期）
- 算力：[NVIDIA Jetson](../wiki/entities/nvidia-jetson.md) · [部署开发板选型](../wiki/comparisons/robot-policy-deployment-dev-board-selection.md)
- 实时系统：[PREEMPT_RT（Linux Foundation Realtime wiki）](https://wiki.linuxfoundation.org/realtime/start)
- 总线与驱动：[EtherCAT](../wiki/concepts/ethercat-protocol.md) · [CAN](../wiki/concepts/can-bus-protocol.md) · [CAN vs EtherCAT](../wiki/comparisons/can-vs-ethercat-joint-bus.md) · [电机驱动固件与总线协议](../wiki/overview/motor-drive-firmware-bus-protocols.md)
- 场景指南：[RL 策略 sim2real 部署条件](../wiki/queries/rl-sim2real-deployment-conditions.md) · [VLA 部署指南](../wiki/queries/vla-deployment-guide.md)

### 学完输出什么

- **先选实现。** 对模型控制器，比较开发版本与目标构建的输出、求解状态和超时处理。对学习策略，可将 Isaac Lab 策略导出为 ONNX，在 MuJoCo 中验证动作，再测 ROS 2 节点的推理周期。
- **再测时序。** 给出采样到执行的测量起止点、设备、样本数、均值、P99、最大延迟与超期比例。只测了进程内耗时就明确标注，不能据此推断整机时延。
- **按条件交付。** 依据 [L6](#l6-sim2real-chain) 分开报告仿真与实测结果。若接入实物，记录保护触发、接管和恢复情况。

### 自测题（学完应能答出）
- 推理频率低于控制频率时，动作怎么衔接？
- 为什么 jitter 往往比平均延迟更危险？
- 导出 ONNX / TensorRT 之后，怎么确认推理结果和 PyTorch 一致？

<details class="selftest-answers">
<summary>参考答案（点击展开）</summary>

<ol>
<li><strong>频率衔接：</strong> 常见做法是推理线程与控制线程解耦：控制线程每周期读取最新动作，对 action chunk 按时间索引取值，或在相邻目标之间插值 / 保持；目标关节位置再由高频 PD 跟踪。</li>
<li><strong>jitter 更危险：</strong> 固定延迟可以在训练中建模（延迟随机化）或在控制器里补偿；jitter 是随机、偶发的超时，训练时难以覆盖，一次长周期就可能让平衡控制失稳，而且难以复现和定位。</li>
<li><strong>一致性验证：</strong> 用同一批固定输入（含边界值）分别跑 PyTorch、ONNX Runtime、TensorRT，比较输出最大绝对误差；FP16 / INT8 量化后要单独设容差，并在 sim2sim 闭环里再验证一次行为。</li>
</ol>
</details>

<a id="module-m12"></a>

### M12 全栈项目

- **准备**　先用 CPU 运行[共用样例](../examples/roadmap/README.md)的脚本取放，核对模块衔接。完整结业另交 M05 与 M07 的同任务对照、M08 回归、M09 抓放、M10 条件策略和 M11 预测对照。脚本调用只证明集成流程，不能据此声称训练了 VLA。
- **动手**　给出“把红色物体放入目标区”的指令。先验证固定基座抓放，再在同一仿真回合连续执行识别、走到桌边、站稳、抓取与放置。用同一回合编号与时间戳串起目标位姿、支撑状态、动作、保护和核验信号。
- **恢复**　同色目标不唯一就暂停并请求确认。用独立物体状态检查物体身份、是否释放、是否稳定留在目标区。模拟抓空或放偏，复核目标和安全条件后最多重试一次。再次失败则停机并请求接管，不得把技能自报成功当作完成。
- **验收**　T3 交正常、恢复成功和重试耗尽三份回放，标出首次异常及负责模块。按[具身测评](depth-embodied-eval.md#lab-d27)报告成功率、误报率和不确定区间，让同伴复跑一个失败回合。进阶到[移动操作](depth-loco-manipulation.md)时，只改一个模块，提出可证伪的改进并做 T5 对照。
- **独立实现与对照**　沿用[脚本取放](../examples/roadmap/manipulation.py)的物体编号，另写独立验收状态机。固定身份和释放检查，比较单帧入区与连续多帧稳定入区两种判据。仅在离线回放中用两版判据给同一批正常、放偏和入区后滑出的片段评分。延长观察窗能减少误报吗？用独立标注核对漏报和确认延迟。

---

<a id="depth-optional-index"></a>

## 可选纵深（独立路线页）

<a id="return-work"></a>

### 纵深练习怎样带回主线

先在下表选一个当前项目的问题。每页开头都有“按目标选读”。**起步**只读指定原理，能画出输入和输出就动手。**任务选读**只补阻碍当前实验的材料。**研究复现**先冻结基线和评测条件，再查代表论文与实现。后面的长清单用于查漏。

把结果送回该页“带回主线”指向的模块。附上可独立运行的实现、版本与命令，列清输入、假设、判据和未覆盖的工况。交一份基线、一份只改一项的对照、一个失败回放和下一项可验证的问题。

例如从 [M03](#module-m03) 带着脚滑时的速度漂移进入[状态估计](depth-state-estimation.md#study-guide)，在同一传感器记录上换估计器，再接回控制器看中止与限幅。只改善了估计误差时，不能据此认定行走更稳定。

主路线偏向"先稳住一条主干"，但真正做研究或做项目时，总要往某个子方向深挖。下面三十八条纵深路径**各自是独立的路线页**，从主路线的某个阶段衔接出去（按各方向起点里程碑的时间先后排列）：

| 纵深路径 | 适合谁 | 主线衔接点 |
|---------|------|-----------|
| [如果目标是 PCB 设计（电路基础 → 首板上电检查 → 原理图与布局 → 调试与量产）](depth-pcb-design.md) | 从第一块板开始核对极性、供电与限流，排查故障时使用仿真或全程断电的教学板 | 任意阶段可入，先做 Stage 0 电路基础 |
| [如果目标是遥操作（人形全身遥操作 + 手指遥操作 → 示范数据/实时接管）](depth-teleoperation.md) | 想让人实时操控人形并采集高质量示范数据 | M02、M04 后可入，示范按控制权标注后交 M06 |
| [如果目标是状态估计与多传感器融合](depth-state-estimation.md) | 用惯导与足接触估计速度，检验滑移对控制的影响 | M02 后从 M03 进入，给 M05 和 M07 交估计状态 |
| [如果目标是运动规划与轨迹生成](depth-motion-planning.md) | 生成避障轨迹，检查时序、跟踪与重规划 | M01、M02 后可入，生成 M05 或 M09 的运动参考 |
| [如果目标是火箭回收控制](depth-rocket-landing.md) | 在下降仿真中验证超时、不可行和迟到的解 | L3 反馈与 L4.3 轨迹优化，见[求解失败后的切换](depth-rocket-landing.md#lab-d03) |
| [如果目标是力矩控制电机设计](depth-torque-motor-design.md) | 分开测电路性能与输出轴力矩闭环 | L2 动力学，复用 PCB 测量记录，见[两档验收](depth-torque-motor-design.md#lab-d04) |
| [如果目标是传统模型控制（LIP/ZMP → MPC → WBC）](depth-classical-control.md) | 想把 model-based 主干写成可运行的控制器 | L2 → L4 |
| [如果目标是人形整机硬件设计（指标预算 → 机械与电气 → 通信 → 整机验收）](depth-humanoid-hardware-design.md) | 设计整机并分别验证安全回路响应与机构停稳 | 建议 L2 前后进入，区分仿真、支撑台架与整机证据 |
| [如果目标是机器人建模与数字孪生（CAD 准备 → URDF/MJCF/USD → 物理与闭链 → 仿真三层 → 标定 V&V → SIL/HIL 数字孪生）](depth-robot-modeling-digital-twin.md) | 想把机器人从 CAD 装配体一路做成物理可信的仿真资产与可联调的数字孪生 | 从 M02 进入，跨引擎回归交 M08，实机标定另验 |
| [如果目标是机器人实时系统与部署工程](depth-realtime-systems.md) | 检查控制时限、指令过期、保护接管与版本回退 | M04 和一条控制基线，部署验收再按 M08 补 M03 |
| [如果目标是安全控制（CLF / CBF / Safe RL）](depth-safe-control.md) | 想给 WBC / MPC / RL 加可证明的安全约束 | 从 M04 的单关节反馈进入，给 M05 和 M08 交保护回放 |
| [如果目标是RSI（递归自我改进）](depth-rsi.md) | 按改进对象选指标，隔离调试、候选筛选与盲测 | 有一条可复跑基线即可，见[评测协议](depth-rsi.md#lab-d09) |
| [如果目标是接触丰富的操作任务](depth-contact-manipulation.md) | 想做装配、插拔、双臂协同等精细接触 | M04、M09 后可入，插装与接触记录交 M12 |
| [如果目标是导航](depth-navigation.md) | 从定位与导航到语言任务，先验证丢失定位后能否安全恢复 | L7.1 / L7.2，见[恢复与误恢复](depth-navigation.md#lab-d11) |
| [如果目标是模型架构](depth-model-architecture.md) | 按表征、动作头或部署预算反推网络选择 | L5 小模型或 L8–L10 策略，见[双向入口](depth-model-architecture.md#lab-d12) |
| [如果目标是双/多机器人协作](depth-multi-robot-collaboration.md) | 从双机会车到车队调度，共载搬运另学闭链力学 | 会画状态图即可做离散对照，见[死锁与到达率](depth-multi-robot-collaboration.md#lab-d13) |
| [如果目标是模仿学习与技能迁移](depth-imitation-learning.md) | 想从人类演示数据驱动机器人技能 | M06 后按来源分流，人体跟踪接 M07，视觉操作接 M10 |
| [如果目标是 RL 运动控制](depth-rl-locomotion.md) | 想用 RL 让人形走起来、不愿从头啃控制理论 | L3 → L5.2 |
| [如果目标是 Loco-Manipulation（移动操作）](depth-loco-manipulation.md) | 想让机器人边走边动手（搬箱、开门、端托盘）| M05 或 M07 中任选一条行走基线，另需 M09 |
| [如果目标是人形足球](depth-humanoid-soccer.md) | 从全向行走到追球射门，按需接入多机战术 | L5 运控基线，见[遮挡与重捕获](depth-humanoid-soccer.md#lab-d17) |
| [如果目标是动作重定向（人体动作 → 机器人参考轨迹）](depth-motion-retargeting.md) | 想搭"人体动作 → 机器人可执行参考"的数据管线 | M02 后可入，离线参考交 M07，实时映射接遥操作 |
| [如果目标是AI 竞速赛车](depth-car-racing.md) | 单车控制可直达系统辨识与安全验证，漂移和多车博弈选修 | L2 动力学与 L3 反馈，见[单车留出测试](depth-car-racing.md#lab-d19) |
| [如果目标是人形群控展演（群舞同步 → 编队走位 → 群体特技仿真）](depth-humanoid-swarm-performance.md) | 在多机仿真中验证失步保护和重新入列，低速实机排练选做 | 能在仿真中训练并跟踪单机参考动作，参见 L5.3 |
| [如果目标是 AI 竞速无人机（动力学与感知 → 轨迹跟踪或竞速 RL → 飞控接管验证）](depth-drone-racing.md) | 在仿真中飞越连续门框，验证断流接管。通过拆桨台架标定与接管复测后可选做受控首飞 | L2 动力学与 L3 反馈，轨迹优化参考 L4.3，训练策略再补 PPO |
| [如果目标是跨本体迁移](depth-cross-embodiment.md) | 换机型先统一接口，再做适配与验收 | 已有单机策略即可，使用人体轨迹时补 L5.4，见[夹爪适配](depth-cross-embodiment.md#lab-d22) |
| [如果目标是 Sim2Real（域差分析 → 资产与执行器对齐 → 分级验证）](depth-sim2real.md) | 验证控制器或策略的仿真域差和部署条件，按需重训，实测选做 | 核对 M03 观测与 M04 反馈记录后，带 L4 控制器、L5.2 策略或同等可复跑基线进入 L6 |
| [如果目标是人形拳击（自主策略或遥操作 → 共同安全验收）](depth-humanoid-boxing.md) | 在仿真中验证限幅、保护接管与停机 | 自主需 L5.1、L5.3 和仿真跟踪基础，遥操作需反馈、限幅与动作映射 |
| [如果目标是ICL（具身上下文学习）](depth-icl.md) | 冻结权重，区分新摆位与未见任务 | M06 分组示范，见[分开测试两种泛化](depth-icl.md#lab-d25) |
| [如果目标是 BFM（人形行为基础模型）](depth-bfm.md) | 想用一个 checkpoint 控住人形全身 | 从 M07 的参考跟踪进入，给 M12 交技能接口与故障回放 |
| [如果目标是具身模型测评（认知 → 世界模型 → 策略成功率 → 运控指标 → sim↔real 校准）](depth-embodied-eval.md) | 想证明/证伪一个具身模型（含运控模型）到底好不好 | L2–L5 的验收侧，L6 / L7 的出具结论环节 |
| [如果目标是感知越障（盲走基线 → 感知策略 → 失效回退）](depth-perceptive-locomotion.md) | 学会跨越障碍，感知失效时在不可盲走的地形上停稳并重规划 | 能在仿真中训练 L5.2 盲走策略 |
| [如果目标是智能体机器人](depth-agentic-robotics.md) | 固定技能从物理核验与恢复直接进入评测，后训练选修 | 有可调用技能与任务判据即可，见[固定技能验收](depth-agentic-robotics.md#lab-d29) |
| [如果目标是动作生成（文本/多模态 → 人形动作）](depth-motion-generation.md) | 想用生成模型造出人体/人形动作 | M02、M06 后可入，训练跟踪器时补 M07 |
| [如果目标是扩散与流匹配策略](depth-robotics-diffusion-dit-flow.md) | 沿论文演进理解动作生成，再对比采样代价 | L5.3 与 L9，见[同任务同预算](depth-robotics-diffusion-dit-flow.md#lab-d31) |
| [如果目标是 VLA（视觉-语言-动作模型）](depth-vla.md) | 想让机器人听懂指令干活 | M06、M09 与 M10 的表征部分，先核对动作接口 |
| [如果目标是 Real2Sim（真实世界 → 可仿真资产/场景/孪生）](depth-real2sim.md) | 想把真实世界压成可训练/可评测的仿真资产 | 从 M02 和 M09 标定进入，留出视角结果交 M08 |
| [如果目标是具身数据（金字塔分层 → 采集 → 清洗标注 → 格式聚合 → 扩增合成 → 配比飞轮）](depth-embodied-data.md) | 想为具身模型建一条可交付的数据供给管线 | M00 与 M06 的数据部分，检查分组后接 M06 训练与 M10 |
| [如果目标是WAM（世界–动作模型）](depth-wam.md) | 在同一任务里核对预测质量与闭环执行 | M11 预测与重规划，见[预测和执行记录](depth-wam.md#lab-d35) |

每条纵深页都有自己的 Stage 划分，可以独立阅读；遇到理论卡点再回主路线对应章节补。


## 常见卡点

### 1. 学了一堆理论，不知道怎么串起来
用同一个站立任务串起建模、反馈和迁移。掌握 L3 后，从 [L4 模型控制或 L5.2 行走策略](#physical-ai-core-path)中选一条。已有可复跑基线时，用原日志核对 M03 观测对时和 M04 关节反馈与限幅，再带着配置和失败回放做 [L6 迁移验证](#l6-sim2real-chain)。

### 2. RL 训练不稳定，不知道怎么调
解决思路：从 IL 初始化 RL 起步（先给一个好的 policy prior），比纯 RL 从零训稳得多。

### 3. 不知道自己的模型对不对
解决思路：先用 WBC / MPC 这类 model-based 方法做 baseline，RL 结果要有对比才知道好不好。

### 4. Sim2Real 差距太大
先复跑同一段指令，逐项核对观测单位、时序和执行器限制。有实测数据时用留出轨迹验证辨识结果。若仍需重训，再根据剩余误差设置域随机化范围，按 [Sim2Real 纵深](depth-sim2real.md)复测。

### 5. Modern Robotics 看完了，但不知道和人形控制怎么接
解决思路：参见 [L−1 的"Modern Robotics 在本路线扮演什么角色"](#一本贯穿全程的教材modern-robotics)。MR 是数学语言 + 固定基机器人基础；真正进入人形后还要补 [Floating Base Dynamics](../wiki/concepts/floating-base-dynamics.md)、[Centroidal Dynamics](../wiki/concepts/centroidal-dynamics.md)、[Contact Dynamics](../wiki/concepts/contact-dynamics.md) 和 [Whole-Body Control](../wiki/concepts/whole-body-control.md)。

### 6. VLA / 世界模型新论文太多，追不过来
解决思路：先用 [How to filter new Physical AI work](#physical-ai-signal-vs-noise) 把它放进 8 层 + 部署中的某一格；放不进去、也没有 paper / code / benchmark 的，先不深学。

---

## 延伸阅读

- 贯穿全程的教材：[Modern Robotics](../wiki/entities/modern-robotics-book.md)
- 工程踩坑补充：[人形机器人运动控制 Know-How](../wiki/overview/humanoid-motion-control-know-how.md) — 传感器噪声、电机热管理、地形适应的真机经验
- 想换方向深挖：见上方 [可选纵深](#depth-optional-index)

## 参考来源

- [Oleg Shipitko · Modern Robotics and Physical AI](https://modernrobotics.ru/en/#program) — 各层「动手试一试」的浏览器实验。课程编号与 Lynch 和 Park 的同名教材章节无关。
- [Modern Robotics 官方 Ch 7](https://modernrobotics.northwestern.edu/nu-gm-book-resource/kinematics-of-closed-chains/) 与 [§11.5 Force Control](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-5-force-control/) — 教材章节与运动学/力控入口。
- [MIT Underactuated Robotics · LQR](https://underactuated.mit.edu/lqr.html) — 有限时域、时变 LQR 与轨迹跟踪；终端代价的 Riccati 递推。
- [Boyd & Vandenberghe, Convex Optimization §4.2–4.4](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) — 凸优化的全局最优性、严格凸与 QP；凸性不等同于唯一解或实时性。
- [Herzog et al., Momentum Control with Hierarchical Inverse Dynamics §2.1，式 (1)–(2)](https://arxiv.org/pdf/1410.7284v2) — 浮动基动力学、广义接触力与驱动力矩的分工。
- [SONIC 部署源码 `control_dt_(0.02)`](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp#L2186) — Control 50 Hz 与独立输入/命令线程的实际分工。
- 各层推荐阅读中的站内概念/方法页、原始论文与官方项目入口；部署判据见 [Sim2Real Checklist](../wiki/queries/sim2real-checklist.md)。
