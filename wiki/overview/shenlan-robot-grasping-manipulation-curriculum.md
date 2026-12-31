---
type: overview
tags: [shenlan, manipulation, grasp, curriculum, learning-path]
status: complete
updated: 2026-12-31
summary: "以八章抓取与操作课表为索引，把经典规划、视觉、抓取、模仿、强化学习、VLA 与部署连成一条可逐项核对的路线。"
original:
  - ../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md
sources:
  - ../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md
related:
  - ./hub-grasp.md
  - ../tasks/manipulation.md
  - ../methods/grasp-pose-estimation.md
---

# 机器人抓取与操作：八章课表枢纽 / Robot Grasping and Manipulation: Eight-Chapter Curriculum Hub

## 一句话定义

以深蓝学院公开课程《机器人抓取与操作：经典方法与端到端》为索引，从经典机器人学走到具身学习与部署，让每个课题都能落到可继续阅读的站内节点。

## 英文缩写速查

| 缩写 | 英文全称 | 用在这里 |
|---|---|---|
| IK | Inverse Kinematics | 把末端参考转换成关节参考 |
| IL | Imitation Learning | 从示范和纠偏学习 |
| RL | Reinforcement Learning | 用环境反馈优化策略 |
| VLA | Vision-Language-Action | 感知与语言条件下的动作模型 |

## 为什么重要

课程地图和算法目录承担不同任务：前者告诉你先学什么、下一节用来解决什么；后者负责保留一手资料、接口和证据。这里与八章一一对齐，已有独立节点直接重用；没有专题页但课表明确要求的方法，本次补上。学习建议是本库整理，不是付费作业答案。若需逐个知识点查看作者原论文、教材和官方文档，请进入[180 项知识点一手资料索引](../../references/papers/robot-grasp-learning-course-primary-reading.md)；该矩阵为独立参考文献匹配，非讲师指定书目。

## 核心原理

```mermaid
flowchart LR
  C1["1 规划、传感与工具"] --> C2["2 经典规划、控制和抓取"]
  C2 --> C3["3 视觉与位姿"]
  C3 --> C4["4 学习式抓取"]
  C4 --> C5["5 模仿学习"]
  C4 --> C6["6 强化学习"]
  C5 --> C7["7 VLM 规划与 VLA 策略"]
  C6 --> C7
  C7 --> C8["8 平滑、滤波、IK 与跟踪"]
  C8 --> C3
```

**覆盖标记：** 🆕 新独立节点；已有链接不重复建页；「归入」表示使用已有的上位方法、相邻证据或章节作为入口，不冒充同名论文。引言、复习、考评环节不各造节点。

### 第一章：抓取与操作入门

| 图中主题 | 知识库入口 |
|---|---|
| 规划概览、刚体记法、旋转与坐标变换、传统方法回顾 | [Modern Robotics](../entities/modern-robotics-book.md) · [刚体运动](../formalizations/lie-group-rigid-body-motions.md) · [三维坐标变换](../formalizations/3d-coordinate-transforms-vision-robotics.md) · [规划与控制纵深](../../roadmap/depth-classical-control.md) |
| 传感器类型、视觉感知任务 | [机器人传感器集成](../methods/robot-sensor-integration.md) · [机器人视觉感知](../methods/robot-visual-perception.md) |
| 监督、强化学习、大模型 | [深度学习基础](../concepts/deep-learning-foundations.md) · [强化学习](../methods/reinforcement-learning.md) · [具身基础模型](hub-embodied-foundation-model.md) |
| 研发流程、ROS、仿真和工具 | [软件集成（含 ROS 接口）](../methods/robot-software-integration.md) · [MuJoCo](../entities/mujoco.md) · [工程系统枢纽](hub-systems-engineering.md) |

### 第二章：经典规划、控制、抓取

| 图中主题 | 知识库入口 |
|---|---|
| 任务/路径规划、采样扩展、RRT | [操控任务](../tasks/manipulation.md) · [RRT](../methods/rrt.md) · [RRT-Connect](../methods/rrt-connect.md) · [RRT* 方法对比](../comparisons/rrt-family-variants.md) |
| 图搜索 A* / Dijkstra、PRM | 🆕 [Dijkstra 与 A*](../methods/graph-search-dijkstra-astar.md) · 🆕 [PRM](../methods/probabilistic-roadmap.md) |
| 轨迹生成与优化 | [轨迹优化](../methods/trajectory-optimization.md) · [Ruckig](../entities/ruckig.md) |
| 控制系统、PD/PI/PID、稳定性、MPC | [控制建模与求解](../concepts/modeling-and-solving-for-control.md) · [PID](../methods/pid-control.md) · [MPC](../methods/model-predictive-control.md) |
| 导纳和阻抗控制 | [导纳](../methods/admittance-control.md) · [阻抗](../concepts/impedance-control.md) |
| 抓取问题、几何与接触检查 | [抓取位姿估计](../methods/grasp-pose-estimation.md) · 🆕 [形封闭](../concepts/form-closure.md) · 🆕 [力封闭](../concepts/force-closure.md) |
| Pick-and-place、按摩、插入与螺纹拆卸 | [操控](../tasks/manipulation.md) 与 [接触丰富操作选型](../queries/contact-rich-manipulation-guide.md)：前者按目标位姿与可达性组织，后两类作为顺应接触、力反馈和失效退出用例，不把课程实物案例看作独立论文或证据。 |

### 第三章：视觉、标定、物体 6D 位姿

| 图中主题 | 知识库入口 |
|---|---|
| 相机模型、RGB/深度、手眼标定、其他传感器 | 🆕 [RGB-D 投影与外参](../concepts/rgbd-camera-model.md) · [手眼标定](../concepts/hand-eye-calibration.md) · [传感器集成](../methods/robot-sensor-integration.md) |
| 神经网络、2D 图像/特征与 3D 点云 | [深度学习基础](../concepts/deep-learning-foundations.md) · [视觉感知](../methods/robot-visual-perception.md) · [PointNet](../entities/paper-rcl-ref-a6e65f34d4c161a2ba59-pointnet-deep-learning-on-point-sets-for-3d-clas.md) · [PointNet++](../entities/paper-pointnet2.md) |
| 6D 表示、数据集与指标、传统对应与求解 | [SE(3) 表示](../formalizations/se3-representation.md) · 🆕 [物体 6D 位姿与 BOP 对称性评测](../methods/object-6d-pose-estimation.md)；其中区分实例级、类别级、未见物体的输入假设。 |
| 已知实例级模型 | 🆕 [PoseCNN](../entities/paper-posecnn.md) · 🆕 [DenseFusion](../entities/paper-densefusion.md) · 🆕 [YOLO 6D](../entities/paper-yolo6d.md) |
| 类别级与新物体基础模型 | 🆕 [NOCS](../entities/paper-nocs.md) 是类别级代表；🆕 [FoundationPose](../entities/paper-foundationpose.md) 区分已知 CAD 和少量参考视图。 |

### 第四章：学习式抓取

| 图中主题 | 知识库入口 |
|---|---|
| 平面抓取、数据与指标 | 🆕 [平面与空间抓取检测](../methods/planar-vs-spatial-grasp-detection.md) · 🆕 [GG-CNN](../entities/paper-gg-cnn.md) · 🆕 [GR-ConvNet](../entities/paper-gr-convnet.md) · 🆕 [NBMOD](../entities/paper-nbmod.md) |
| Grasp-Det-Seg | 🆕 [联合实例分割与抓取检测](../methods/joint-grasp-detection-segmentation.md)。作者仓名 grasp_det_seg_cnn 最接近截图标签；节点并列 RGB-only ICRA 原文和深度感知的 BMVC 扩展，不把截图短名当作课程的确切论文引用。 |
| 6DoF 抓取的管线、数据与度量 | 🆕 [6-DOF GraspNet](../entities/paper-6dof-graspnet.md) · [GraspNet-1Billion](../entities/painode-218-graspnet1billion.md) · [Contact-GraspNet](../entities/painode-214-contactgraspnet.md) · [抓取策略选型](../queries/grasp-policy-selection.md) |
| 视觉运动策略、料箱杂乱、语言抓取、多指灵巧抓取 | [抓取枢纽](hub-grasp.md) · [扩散策略](../methods/diffusion-policy.md) · [开放词汇部件抓取](../entities/paper-aff-2406-05951-open-vocabulary-part-based-grasping.md) · [DexGraspNet](../entities/paper-rcl-2210-02697-dexgraspnet-a-large-scale-robotic-dexterous-gras.md) |

### 第五章：模仿学习

| 图中主题 | 知识库入口 |
|---|---|
| 模仿学习、MDP、BC 与数据/评测、闭环偏移 | [模仿学习](../methods/imitation-learning.md) · 🆕 [MDP / POMDP](../concepts/mdp-pomdp.md) · [行为克隆](../methods/behavior-cloning.md) · [闭环 Covariate Shift](../concepts/closed-loop-covariate-shift.md) · [具身测评](../methods/embodied-agent-benchmarking.md) |
| 交互专家、顺序归约、DAgger、SIMLe、特权老师 | 🆕 [顺序模仿归约](../entities/paper-sequential-reductions.md) · [DAgger](../methods/dagger.md) · 🆕 [SIMILE](../entities/paper-simile.md)（2016，与 [SMILe](../entities/paper-sequential-reductions.md) 2010 不同；截图拼写不足以唯一确定） · [特权教师与学生](../methods/teacher-student-dagger-training.md) |
| 逆强化学习、序列/生成式模仿、GAIL | [逆强化学习](../methods/inverse-reinforcement-learning.md) · [动作块](../methods/action-chunking.md) · [扩散策略](../methods/diffusion-policy.md) · 🆕 [GAIL](../entities/paper-gail.md) |

### 第六章：强化学习

| 图中主题 | 知识库入口 |
|---|---|
| MDP/POMDP、价值函数、价值/策略迭代 | 🆕 [MDP / POMDP](../concepts/mdp-pomdp.md) · [贝尔曼方程](../formalizations/bellman-equation.md) · 🆕 [价值及策略迭代](../methods/dynamic-programming-value-policy-iteration.md) |
| 价值法、Fitted Q、Q-learning、DQN | [价值法](../methods/value-based-reinforcement-learning.md) · 🆕 [Fitted Q](../entities/paper-fitted-q.md) · 🆕 [Q-learning](../methods/q-learning.md) · [Nature DQN](../entities/paper-human-level-control-deep-reinforcement-learning.md) |
| 策略评估与梯度、REINFORCE、基线、on/off-policy、重要性采样、DDPG | 🆕 [策略梯度与 REINFORCE](../methods/policy-gradient-reinforce.md) · [在线与离线 RL 对比](../comparisons/online-vs-offline-rl.md) · 🆕 [DDPG](../entities/paper-ddpg.md) |
| Actor–Critic、A3C、GAE | 🆕 [Actor–Critic](../methods/actor-critic.md) · 🆕 [A3C](../entities/paper-a3c.md) · [GAE](../methods/gae.md) |
| 离线 RL、逆 RL、基于模型的 RL 与机器人实践 | [在线/离线 RL](../comparisons/online-vs-offline-rl.md) · 🆕 [D4RL](../entities/paper-d4rl.md) · [逆强化学习](../methods/inverse-reinforcement-learning.md) · [Model-based RL](../methods/model-based-rl.md) · [导入实践的训练框架](humanoid-rl-policy-training-five-modules.md) |

### 第七章：VLM 规划与 VLA

| 图中主题 | 知识库入口 |
|---|---|
| VLA vs VLM/LLM 与视觉运动策略 | [VLA](../methods/vla.md) · [语言模型控制接口](../concepts/llm-robotics-control-interfaces.md) · [规划反馈](../methods/agent-planning-feedback.md) |
| Transformer 实现/变体、生成模型、VAE、扩散训练 | [Transformer](../concepts/transformer.md) · [Illustrated Transformer](../entities/illustrated-transformer.md) · [ViT](../concepts/vision-transformer.md) · [VAE](../concepts/vae.md) · [Diffusion](../concepts/diffusion-model.md) · 🆕 [DDPM](../entities/paper-ddpm.md) |
| ACT 架构、序列解码、扩散策略与训练/推理 | [ACT](../entities/paper-act.md) · [动作块与时间集成](../methods/action-chunking.md) · [Diffusion Policy](../methods/diffusion-policy.md)；轨迹按块预测与逐 token 自回归应与执行时钟分开。 |
| ALOHA Unleashed、Mobile ALOHA、YAY | 🆕 [ALOHA Unleashed](../entities/paper-aloha-unleashed.md) · [Mobile ALOHA 原论文与官方实现](../entities/repo-markfzp-mobile-aloha.md)（复用既有独立节点） · [Yell At Your Robot](../entities/paper-agentic-2403-12910.md) |
| Microsoft 机器人实验与 LLM 系列、SayCan、Code as Policies | 🆕 [微软 ChatGPT for Robotics](../entities/paper-chatgpt-robotics.md) · [SayCan](../entities/paper-saycan.md) · [Code as Policies 原论文](../entities/paper-pai-2209-07753-codeaspolicies.md)；课表没有枚举 Microsoft 系列的其他项目，不额外认领。 |
| CoT、机器人规划、翻译/验证与 PDDL、PaLM-E | 🆕 [CoT 提示](../entities/paper-chain-of-thought.md) · [ECoT](../entities/paper-ecot.md) · [LLM+P](../entities/paper-llm-p.md) · [规划反馈](../methods/agent-planning-feedback.md) · [PaLM-E](../entities/paper-palm-e-embodied-language-model.md) |
| RT-1、RT-2、RT-X、RT-H、AutoRT | [RT-1](../entities/paper-rt-1.md) · [RT-2](../entities/paper-rt-2.md) · [Open X-Embodiment / RT-X](../entities/paper-open-x-embodiment.md) · 🆕 [RT-H](../entities/paper-rt-h.md) · 🆕 [AutoRT](../entities/paper-autort.md) |
| Octo、OpenVLA、RDT、π₀ 的模型、代码、数据与评测 | [Octo](../entities/paper-octo.md) · [OpenVLA](../entities/paper-openvla.md) · [RDT-1B](../entities/paper-rdt-1b.md) · [π₀](../entities/paper-pi0.md) |
| Minari、D4RL、OXE，数据、基准与 Sim2Real | 🆕 [Minari](../entities/minari.md) · 🆕 [D4RL](../entities/paper-d4rl.md) · [OXE 数据口径](../concepts/open-x-embodiment.md) · [具身评测基准枢纽](hub-embodied-eval-benchmark.md) · [Sim2Real 枢纽](hub-sim2real.md) |

### 第八章：工程优化与复盘

| 图中主题 | 知识库入口 |
|---|---|
| Action Chunk 平滑 | [动作块与时间集成](../methods/action-chunking.md) · [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md) |
| 卡尔曼位姿滤波、IK、轨迹跟踪 | [卡尔曼滤波](../formalizations/kalman-filter.md) · [逆运动学](../formalizations/inverse-kinematics.md) · 🆕 [带时间戳的目标位姿滤波与跟踪](../methods/timestamped-target-pose-tracking.md) |
| 最终验收 | 分开记模型推理时间、跟踪误差、接触异常、取物成功和恢复耗时；从 [Sim2Real 工程闭环](../queries/sim2real-closed-loop-engineering.md) 选验收项。 |

## 工程实践

官方公开大纲列出七个实践项目：ACT + MuJoCo、PiPER 的 RRT、PoseCNN 估姿与抓取、GR-ConvNet、Diffusion Policy、RL 逆运动学抓取、GR00T N1 + LIBERO。这里给的是学习入口与复现实验设计，不表示课程专用代码、课件、数据或参考答案均公开。可先挑一个固定物体，依次做静态位姿核验、轨迹碰撞检查、闭环接触和带扰动成功率四项对照。

## 局限与风险

课表中的「其它方法」「总结」是学习导航而非可唯一识别的实体。用户给的截图作为核对章序，不向仓库发布原图；公开大纲与截图细粒度的差异只按所见标注。论文与代码的开源范围在各节点分别说明，不能从课程作业名称推断可复现性。

## 关联页面

- [抓取与接触枢纽](hub-grasp.md)
- [接触操作纵深](../../roadmap/depth-contact-manipulation.md)
- [模仿学习纵深](../../roadmap/depth-imitation-learning.md)
- [VLA 纵深](../../roadmap/depth-vla.md)

## 参考来源

- [深蓝学院官方公开课纲](https://www.shenlanxueyuan.com/course/937) · [课程来源归档](../../sources/courses/shenlan-robot-grasping-manipulation-syllabus.md)。各独立节点另列自己的原论文或官方文档。

## 继续阅读

首次实践从第二到四章做传统的「估姿→选抓→规划→执行」；再用第五到七章的策略在相同物体与判据上跑对照，最后用第八章的时间戳与跟踪指标判断哪一层真的变好了。
