# Robotics Notebooks Index

本项目以运动控制为切入口，通向机器人全栈工程能力。

这是知识入口总索引。**如果你第一次来，从 [README](README.md) 开始**，那里有完整的使用说明。

---

## 快速入口

| 你的目标 | 从这里进入 |
|---------|-----------|
| 想有一条学习路线照着走 | [主路线：运动控制 → 物理智能全栈成长路线](roadmap/motion-control.md) |
| 想从零学 PCB 设计（驱动板 / 传感器板 / 主控板） | [PCB 设计纵深路线](roadmap/depth-pcb-design.md) |
| 想遥操作人形采集数据（全身 + 手指） | [遥操作纵深路线](roadmap/depth-teleoperation.md) |
| 想用惯导和足接触估计速度并检验滑移影响 | [状态估计与多传感器融合纵深路线](roadmap/depth-state-estimation.md) |
| 想生成避障轨迹并验证跟踪、停稳与重规划 | [运动规划与轨迹生成纵深路线](roadmap/depth-motion-planning.md) |
| 想让火箭自主返回并精确竖直着陆 | [火箭回收控制纵深路线](roadmap/depth-rocket-landing.md) |
| 想设计力矩控制关节电机 | [力矩电机设计纵深路线](roadmap/depth-torque-motor-design.md) |
| 想学传统模型控制（MPC/WBC）| [传统控制纵深路线](roadmap/depth-classical-control.md) |
| 想设计人形整机硬件（机械 + 电气 + 通信） | [整机硬件设计纵深路线](roadmap/depth-humanoid-hardware-design.md) |
| 想从 CAD 建出物理可信的机器人仿真模型与数字孪生 | [机器人建模与数字孪生纵深路线](roadmap/depth-robot-modeling-digital-twin.md) |
| 想检查控制时限、指令过期、保护接管与版本回退 | [机器人实时系统与部署工程纵深路线](roadmap/depth-realtime-systems.md) |
| 想学安全控制（CLF/CBF）| [安全控制纵深路线](roadmap/depth-safe-control.md) |
| 想让研发闭环自己变强（递归自我改进） | [RSI 纵深路线](roadmap/depth-rsi.md) |
| 想做接触丰富的操作任务 | [接触操作纵深路线](roadmap/depth-contact-manipulation.md) |
| 想让机器人自主从 A 到 B | [导航纵深路线](roadmap/depth-navigation.md) |
| 想给策略挑网络结构（骨干 / 动作头 / 多模态基座） | [模型架构纵深路线](roadmap/depth-model-architecture.md) |
| 想让多台机器人协同搬运、互作用与车队调度 | [双/多机器人协作纵深路线](roadmap/depth-multi-robot-collaboration.md) |
| 想学模仿学习与技能迁移 | [模仿学习纵深路线](roadmap/depth-imitation-learning.md) |
| 想用强化学习做 locomotion | [RL 纵深路线](roadmap/depth-rl-locomotion.md) |
| 想让机器人边走边动手 | [Loco-Manipulation 纵深路线](roadmap/depth-loco-manipulation.md) |
| 想让机器人追球射门打比赛 | [人形足球纵深路线](roadmap/depth-humanoid-soccer.md) |
| 想把人体动作变成机器人参考轨迹 | [动作重定向纵深路线](roadmap/depth-motion-retargeting.md) |
| 想让自主赛车同时掌握不漂移抓地极限与大侧偏角稳定漂移 | [AI 竞速赛车纵深路线](roadmap/depth-car-racing.md) |
| 想让一群人形同台跳舞变队形炫技 | [人形群控展演纵深路线](roadmap/depth-humanoid-swarm-performance.md) |
| 想让四旋翼无人机以冠军级速度自主飞越三维门框赛道 | [AI 竞速无人机纵深路线](roadmap/depth-drone-racing.md) |
| 想让一个策略适配不同本体（换夹爪 / 换机型 / 换形态） | [跨本体迁移纵深路线](roadmap/depth-cross-embodiment.md) |
| 想让仿真训好的策略稳上真机 | [Sim2Real 纵深路线](roadmap/depth-sim2real.md) |
| 想让两台人形在擂台上对打 | [人形拳击纵深路线](roadmap/depth-humanoid-boxing.md) |
| 想让机器人读完一条示范就会新任务 | [ICL 纵深路线](roadmap/depth-icl.md) |
| 想做人形全身行为基础模型 | [BFM 纵深路线](roadmap/depth-bfm.md) |
| 想证明/证伪一个具身模型（含运控模型）到底好不好 | [具身模型测评纵深路线](roadmap/depth-embodied-eval.md) |
| 想让机器人看地形越障 | [感知越障纵深路线](roadmap/depth-perceptive-locomotion.md) |
| 想让机器人用基础模型 + 执行框架自主规划、调用技能、核验物理结果与恢复 | [智能体机器人纵深路线](roadmap/depth-agentic-robotics.md) |
| 想用生成模型造人形动作 | [动作生成纵深路线](roadmap/depth-motion-generation.md) |
| 想沿 Diffusion Policy → DiT → Flow → GR00T 读动作生成演进 | [扩散与流匹配策略（Diffusion & Flow Matching）](roadmap/depth-robotics-diffusion-dit-flow.md) |
| 想让机器人听懂指令干活 | [VLA 纵深路线](roadmap/depth-vla.md) |
| 想把真实世界变成可训练/可评测的仿真资产 | [Real2Sim 纵深路线](roadmap/depth-real2sim.md) |
| 想为具身模型建一条可交付的数据供给管线 | [具身数据纵深路线](roadmap/depth-embodied-data.md) |
| 想让策略预知动作如何改变世界 | [WAM 纵深路线](roadmap/depth-wam.md) |
| 想理解 Physical AI 的定义、闭环与技术版图 | [Physical AI 总览](wiki/overview/physical-ai.md) |
| 想看知识概念和方法 | [浏览全站主题导览](https://imchong.github.io/Robotics_Notebooks/hubs.html) |
| 想看模块关系和依赖 | [tech-map 总览](tech-map/overview.md) |
| 想浏览 CAE/CFD 代理工具与技能项目 | [CAE/CFD 项目总览](wiki/overview/cae-cfd-agent-skills-landscape.md) |

> 纵深路线按各方向起点里程碑的历史顺序排列，排序依据见 [README](README.md) 与 [roadmap 总览](roadmap/README.md)。

---

## 四个模块的分工

如果你想知道每个目录负责什么：

### wiki/ — 结构化知识页
回答"某个概念或方法是什么"。

重点页面：
- [Optimal Control (OCP)](wiki/concepts/optimal-control.md)
- [LIP / ZMP](wiki/concepts/lip-zmp.md)
- [Centroidal Dynamics](wiki/concepts/centroidal-dynamics.md)
- [TSID](wiki/concepts/tsid.md)
- [Whole-Body Control](wiki/concepts/whole-body-control.md)
- [State Estimation](wiki/concepts/state-estimation.md)
- [System Identification](wiki/concepts/system-identification.md)
- [Floating Base Dynamics](wiki/concepts/floating-base-dynamics.md)
- [Contact Dynamics](wiki/concepts/contact-dynamics.md)
- [Capture Point / DCM](wiki/concepts/capture-point-dcm.md)
- [Sim2Real](wiki/concepts/sim2real.md)
- [Reinforcement Learning](wiki/methods/reinforcement-learning.md)
- [Imitation Learning](wiki/methods/imitation-learning.md)
- [Inverse Reinforcement Learning](wiki/methods/inverse-reinforcement-learning.md)（从演示推断奖励再交给 RL；MaxEnt / GAIL / AIRL）
- [Cartpole 问题](wiki/concepts/cartpole.md)（倒立摆小车：`CartPole-v1` 与 `Isaac-Cartpole-v0` 对照）
- [Residual Policy Learning](wiki/methods/residual-policy-learning.md)（base + 残差统一框架：经典 RPL/Residual RL → RFC → Versatile Jumping → G1 上 RuN/ResMimic 九篇谱系）
- [AI 架构地图](wiki/overview/ai-architecture-map.md)（前馈 / 空间 / 序列 / 生成 / 图 / 决策六支：MLP→VLA 骨干选型）
- [PyTorch](wiki/entities/pytorch.md)
- [TensorFlow](wiki/entities/tensorflow.md)
- [世界模型功能分类（Renderer / Simulator / Planner）](wiki/concepts/functional-taxonomy-world-models.md)（Fei-Fei / World Labs：按 POMDP 输出消歧；上海人工智能实验室补表征轴）
- [World Action Models（WAM）](wiki/concepts/world-action-models.md)（联合未来–动作分布的具身策略范式；综述与 Awesome-WAM 资源入口）
- [Pelican-Unified 1.0（UEI）](wiki/methods/pelican-unified-1.md)（Qwen3-VL 推理末态 \(z\) + Wan 系 UFG：同一扩散去噪联合未来视频与动作；arXiv:2605.15153）
- [mimic-video（VAM）](wiki/methods/mimic-video.md)（互联网视频潜计划 + 流匹配动作解码；arXiv:2512.15692）
- [DeFI（解耦前向/逆动力学 VLA）](wiki/methods/defi-decoupled-dynamics-vla.md)（GFDM + GIDM 分阶段预训练；arXiv:2604.16391）
- [MINT（Mimic Intent, Not Just Trajectories）](wiki/entities/paper-mint-vla.md)（RSS 2026：频域意图分词 + 单样本迁移；arXiv:2602.08602）
- [EgoScale](wiki/methods/egoscale.md)（2 万小时级 egocentric 人视频预训练 VLA + 对齐 mid-training；arXiv:2602.16710）
- [EgoVerse](wiki/entities/paper-egoverse.md)（联盟式 egocentric 人示教活数据集 + 跨实验室人→机共训研究；arXiv:2604.07607）
- [CoMind / Be My Eye](wiki/entities/paper-be-my-eye-comind.md)（星尘智能双机器人任务相关上下文共享：32-token 双向通信与接收端动作监督；arXiv:2611.12295）
- [ENPIRE](wiki/methods/enpire.md)（coding agent 真机策略自改进闭环：EN–PI–R–E 四模块 + AutoEnvBench；NVIDIA GEAR 2026）
- [Model Predictive Control (MPC)](wiki/methods/model-predictive-control.md)
- [Trajectory Optimization](wiki/methods/trajectory-optimization.md)
- [Locomotion](wiki/tasks/locomotion.md)
- [WBC vs RL](wiki/comparisons/wbc-vs-rl.md)
- [Isaac Gym / Isaac Sim / Isaac Lab](wiki/entities/isaac-gym-isaac-lab.md)（总览）
- [Isaac Sim](wiki/entities/isaac-sim.md) · [Isaac Lab](wiki/entities/isaac-lab.md) · [Isaac Gym](wiki/entities/isaac-gym.md)
- [NVIDIA Getting Started With Isaac Lab](wiki/entities/nvidia-getting-started-isaac-lab.md)（官方 RL 入门四模块：Cartpole → UR10 reach → sim-to-real 分类）
- [Robotic World Model（ETH RSL，RWM / RWM-U）](wiki/entities/robotic-world-model-eth-rsl.md)（Isaac Lab 扩展 + Lite 离线仓；集成 RNN 动力学与想象 rollout 的 MBRL 参考实现）
- [SAGE（执行器 Sim2Real 间隙估计）](wiki/entities/sage-sim2real-actuator-gap-estimator.md)（Isaac 重放与真机对齐、关节级 gap 指标与成对数据）
- [Genesis (仿真器)](wiki/entities/genesis-sim.md)
- [OmniSim](wiki/entities/omnisim.md)（Webots 独立 fork：HTTP/MCP 驱动、Newton 唯一物理）
- [MuJoCo](wiki/entities/mujoco.md)
- [dm_control / Control Suite](wiki/entities/dm-control.md)
- [MuJoCo MJX](wiki/entities/mujoco-mjx.md)（JAX/XLA 版 MuJoCo，GPU 批量与可微 rollout）
- [NVIDIA Warp](wiki/entities/nvidia-warp.md)（`warp-lang`：Python JIT 到 CPU/CUDA；Newton / MJWarp 计算底座）
- [MuJoCo Warp](wiki/entities/mujoco-warp.md)（GPU 版 MuJoCo；Newton 主要刚体后端，Warp AD 未通）
- [Brax](wiki/entities/brax.md)（JAX 可微物理与 RL 训练；与 MJX、MuJoCo Playground 的官方组合指引）
- [legged_gym](wiki/entities/legged-gym.md)
- [Pinocchio](wiki/entities/pinocchio.md)
- [AprilTag](wiki/entities/april-tag.md)
- [Agent Reach](wiki/entities/agent-reach.md)（编码代理互联网接入脚手架：CLI + doctor + 可插拔渠道；上游 yt-dlp / gh / MCP 等）
- [AnyGrasp（抓取感知 SDK）](wiki/entities/anygrasp.md)
- [MoveIt 2](wiki/entities/moveit2.md)（ROS 2 机械臂运动规划、Planning Scene、OMPL/Pilz/CHOMP 与 MTC pick-and-place）
- [Grasp Pose Estimation（抓取位姿估计）](wiki/methods/grasp-pose-estimation.md)（6-DoF 抓取检测谱系：GraspNet → Contact-GraspNet → GSNet/Graspness/AnyGrasp，含点云/RGBD 输入与评测指标）
- [Crocoddyl](wiki/entities/crocoddyl.md)
- [cuRobo](wiki/entities/curobo.md)
- [Unitree](wiki/entities/unitree.md)
- [市面知名机器人平台纵览](wiki/overview/notable-commercial-robot-platforms.md)（人形 / 四足高频品牌索引）
- [机器人开源宝库（微信策展第01期）](wiki/overview/robot-open-source-wechat-issue01-curator.md)（10 个开源整机/平台：傅利叶 N1、智元 X1、天工、ODRI、BHL、Orca、TurtleBot3、ROBOTIS 等）
- [机器人开源宝库（微信策展第02期）](wiki/overview/robot-open-source-wechat-issue02-curator.md)（Reachy2、Poppy、InMoov、Doggo/Pupper、myCobot 320、myAGV、TidyBot2、Kinova Gen3、Franka R3、PAROL6）
- [四足机器人（Quadruped Robot）](wiki/entities/quadruped-robot.md)
- [轮足四足机器人（四轮足）](wiki/concepts/wheel-legged-quadruped.md)（Go2W 类混合滚动–步态）
- [轮腿双足（双轮足）](wiki/concepts/wheel-legged-biped.md)（TITA / Flamingo / CJ-003：两轮倒立摆 + 可调腿长）
- [MotionCode™](wiki/entities/motioncode.md)（人体运动数据与 Mind 线人形训练叙事）
- [HumanNet](wiki/entities/humannet.md)（百万小时级人中心视频语料；VLA/IL 人类侧预训练参照）
- [Xiaomi-Robotics-0](wiki/entities/xiaomi-robotics-0.md)（小米开源 VLA；Qwen3-VL + DiT flow matching，异步 action chunk 部署）
- [Xiaomi-Robotics-U0](wiki/entities/xiaomi-robotics-u0.md)（小米 38B 统一具身合成世界基础模型；多视角场景/迁移/视频 + 策略数据增广）
- [Project Instinct](wiki/entities/project-instinct.md)（人形全身动态控制研究站群：接触丰富 Shadowing、感知跑酷、野外徒步）
- [人形腿部行星滚柱丝杠直线驱动（PRS）](wiki/concepts/planetary-roller-screw-humanoid-leg-actuation.md)（Optimus 类腿部直线执行器 + 连杆：负载/自锁/力控 vs 动态带宽的权衡）
- [人形机器人并联关节解算](wiki/concepts/humanoid-parallel-joint-kinematics.md)（闭链踝、力分配与仿真接口分层）
- [文字生成 CAD（Text-to-CAD）](wiki/concepts/text-to-cad.md)（可用早期：概念件 / 脚本参数化 / STEP 衔接；整机装配仍以专业 CAD 为主）
- [CAD Skills（earthtojake/text-to-cad）](wiki/entities/cad-skills.md)（Agent Skills：build123d STEP-first + URDF/SRDF/SDF + 制造/打印全链路）
- [Articraft](wiki/entities/articraft.md)（agent + SDK + harness：可关节 3D 仿真资产与 Articraft-10K；arXiv:2605.15187）
- [World Labs](wiki/entities/world-labs.md)（空间智能：Marble 生成式 3D 世界 + Spark 流式 3DGS Web 渲染）
- [Superpowers（obra）](wiki/entities/superpowers-obra.md)（编码代理可组合技能 + TDD / worktree / 子代理交付；与 LLM Wiki 规约对照）
- [Skills For Real Engineers（mattpocock）](wiki/entities/mattpocock-skills.md)（轻量可组合工程技能：grill、CONTEXT.md、TDD、架构卫生；skills.sh 安装）
- [HumanLayer Skills](wiki/entities/humanlayer-skills.md)（Claude Code 技能：`<important if>` harness、控制论式 agentic loop、GHA 迭代维护）
- [Logo Design Skill](wiki/entities/logo-design-skill.md)（跨代理 Logo 设计流程：brief、SVG 构造、尺寸测试与用户选向检查点）
- [Get It. Study Companion](wiki/entities/get-it-study-companion.md)（本地优先 PDF 学习应用：概念可视化、知识图谱、主动回忆与测验）
- [Cloudflare Security Audit Skill](wiki/entities/cloudflare-security-audit-skill.md)（六阶段 agent 安全审计：coverage ledger + 对抗验证 + findings.json）
- [SenseNova-Skills（OpenSenseNova）](wiki/entities/sensenova-skills.md)（Agent Skills 办公技能库：信息图/PPT/Excel/深度研究；Hermes/OpenClaw + SenseNova API）
- [Hermes Agent（Nous Research）](wiki/entities/hermes-agent.md)（常驻自主代理：网关 + 记忆/技能闭环 + 多沙箱 + cron/子代理；MIT）
- [DeepSeek Harness（dsh）](wiki/entities/deepseek-harness.md)（深度求索官方插件化 agent 运行时：Cordis + Web/headless/Python SDK；MIT，开发者预览）
- [openJiuwen（开放九问）](wiki/entities/openjiuwen.md)（华为共建开源 Agent 平台：WorkSwarm / 协同工程；GitHub + AtomGit）
- [ScienceDiscovery](wiki/entities/sciencediscovery.md)（openJiuwen 本地 AI 科研工作台：MCP 文献 + Bubblewrap 沙箱 + CAS 溯源；Apache-2.0）

### roadmap/ — 成长路线
回答"应该先学什么、再学什么、学完输出什么"。

核心路线：
- [主路线：运动控制 → 物理智能全栈成长路线](roadmap/motion-control.md)（含 RL / IL / 安全 / 接触操作等 [可选纵深](roadmap/motion-control.md#depth-optional-index)）

### tech-map/ — 技术栈地图
回答"模块之间是什么关系"。

- [技术栈模块总览](tech-map/overview.md)

### references/ — 论文导航
按主题整理的论文列表，补充 wiki 的深度阅读需求。

---

## 当前推荐阅读顺序

如果你从人形机器人运动控制切入，建议顺序：

1. [LIP / ZMP](wiki/concepts/lip-zmp.md)
2. [Centroidal Dynamics](wiki/concepts/centroidal-dynamics.md)
3. [Trajectory Optimization](wiki/methods/trajectory-optimization.md)
4. [Model Predictive Control (MPC)](wiki/methods/model-predictive-control.md)
5. [TSID](wiki/concepts/tsid.md)
6. [Whole-Body Control](wiki/concepts/whole-body-control.md)
7. [State Estimation](wiki/concepts/state-estimation.md)
8. [System Identification](wiki/concepts/system-identification.md)
9. [Sim2Real](wiki/concepts/sim2real.md)
10. [Locomotion](wiki/tasks/locomotion.md)

---

## 当前主线知识链

```
LIP / ZMP
  ↓
Centroidal Dynamics
  ↓
Trajectory Optimization / MPC
  ↓
TSID / WBC
  ↓
State Estimation / System Identification / Sim2Real
```

---

## Obsidian Dataview 动态查询

> 以下查询块在 Obsidian + Dataview 插件中可直接使用。在 GitHub/普通 Markdown 渲染器中显示为代码块。

**查看所有 concept 页面及状态：**
```dataview
TABLE status, tags FROM "wiki/concepts"
SORT file.name ASC
```

**查看所有 draft 状态的页面（待完善）：**
```dataview
TABLE type, file.folder FROM "wiki"
WHERE status = "draft"
SORT type ASC
```

**查看带 rl 标签的所有页面：**
```dataview
LIST FROM "wiki"
WHERE contains(tags, "rl")
SORT type ASC
```

---

## 与其他项目的边界

- [`Robot_Learning_Paper_Notebooks`](https://github.com/ImChong/Robot_Learning_Paper_Notebooks)：单篇论文深读
- [`Robotics_Notebooks`](https://github.com/ImChong/Robotics_Notebooks)：跨模块知识组织
- [`ImChong.github.io`](https://github.com/ImChong/ImChong.github.io)：个人简历

> 论文项目负责点，技术栈项目负责线和面，个人主页负责展示。

---

## 完整页面目录

全站 8,000+ 页面清单与主题索引请直接访问在线 **[主题与全站导览](https://imchong.github.io/Robotics_Notebooks/hubs.html)**（本仓本地可通过 `make catalog` 按需生成 `catalog.md`）。本页只保留核心入口、推荐顺序与主线知识链，便于第一次访问时快速定位。
