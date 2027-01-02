---

type: entity
tags: [paper, humanoid, loco-manipulation, visual-rl, sim2real, hierarchical-control, teacher-student, dagger, ppo, keypoint-tracking, depth, humanoid-paper-notebooks, stanford]
status: complete
updated: 2027-01-02
original:
  - ../../sources/papers/humanoid_pnb_visualmimic.md
  - ../../sources/papers/visualmimic_arxiv_2509_20322.md
arxiv: "2509.20322"
venue: "2025 · arXiv"
code: https://github.com/visualmimic/VisualMimic
related:
  - ../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md
  - ../overview/humanoid-paper-notebooks-index.md
  - ../tasks/loco-manipulation.md
  - ../concepts/sim2real.md
  - ../concepts/privileged-training.md
  - ../methods/reinforcement-learning.md
  - ./paper-twist.md
  - ./videomimic.md
  - ./paper-resmimic.md
  - ./paper-vicar-contact-aware-video-imitation.md
  - ./paper-viral-humanoid-visual-sim2real.md
  - ./paper-dreammimic.md
  - ./yanjie-ze.md
  - ./paper-egohtr.md
sources:
  - ../../sources/papers/visualmimic_arxiv_2509_20322.md
  - ../../sources/papers/humanoid_pnb_visualmimic.md
  - ../../sources/repos/visualmimic.md
  - ../../sources/sites/visualmimic-github-io.md
summary: "VisualMimic（arXiv:2509.20322，Stanford）用分层 teacher–student 把 egocentric 深度 visuomotor 与全身关键点跟踪结合，真机零样本完成 push/lift/kick/dribble 等 loco-manipulation 并泛化户外。"
authors:
  - "Shaofeng Yin"
  - "Yanjie Ze"
  - "Hong-Xing Yu"
  - "C. Karen Liu"
  - "Jiajun Wu"
---

# VisualMimic（Visual Humanoid Loco-Manipulation via Motion Tracking and Generation）

**VisualMimic**（arXiv:[2509.20322](https://arxiv.org/abs/2509.20322)，Stanford，[项目页](https://visualmimic.github.io/)，[代码](https://github.com/visualmimic/VisualMimic)）提出 **视觉 sim-to-real 分层框架**：**任务无关低层关键点跟踪器**（从人类动作蒸馏）+ **任务专用高层 visuomotor 关键点生成器**（从特权状态教师蒸馏），在真机 **零样本** 完成 **push / lift / kick / dribble** 等全身 loco-manipulation，并展示 **户外** 时空泛化。本页为知识库 **策展摘要**；姊妹仓库 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 深读笔记仍待撰写。

> 署名核对（2027-01-02）：[arXiv:2509.20322v2 作者元数据](https://arxiv.org/abs/2509.20322v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

把 **egocentric 深度视觉** 与 **人类动作先验的全身关键点跟踪** 用 **双 teacher–student 蒸馏** 串成可部署的分层 visuomotor 栈，使 sim 中训出的策略 **无需外置 MoCap** 即可在真机做 **全身–物体** 交互。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 教师策略用 PPO 在仿真中优化任务/跟踪奖励 |
| WBC | Whole-Body Control | 低层 tracker 承担全身平衡与协调执行 |
| Sim2Real | Simulation to Real | 深度 masking + 零样本真机部署 |
| HMS | Human Motion Space | 人类动作数据集统计空间；用于 clip 高层动作 |
| DAgger | Dataset Aggregation | 低层 motion→keypoint 与高层 state→vision 蒸馏 |
| PPO | Proximal Policy Optimization | 低/高层教师策略的 on-policy 训练算法 |
| GMR | General Motion Retargeting | AMASS/OMOMO 人体动作 → 人形参考 |
| Loco-Manip | Loco-Manipulation | 行走与操作动力学耦合的全身任务 |

## 为什么重要

- **三维能力同时成立：** 论文 Table I 强调相对 TWIST（无视觉）、VideoMimic（无 loco-manip/全身 dex）、Hitter（无视觉/全身 dex）等，VisualMimic 同时覆盖 **Whole-Body Dexterity + Loco-Manipulation + Visual Policy**。
- **接口设计可复用：** 高层只生成 **root + 5 关键点**（头/双手/双足）命令，低层共享一次训练、多任务复用——降低每条任务的 RL 探索维度。
- **无需配对人–物 MoCap：** 任务奖励仅需 approach / forward progress 等轻量 shaping，与 [ResMimic](./paper-resmimic.md) 等依赖 OptiTrack 人–物轨迹的路线形成对照。
- **真机证据完整：** 含 **大箱全身 push（3.8 kg）**、**足球盘带**、**失败恢复** 与 **户外光照/地面变化**；项目页展示跨时段、跨地点 push 泛化。
- **同作者技术线：** Yanjie Ze 等延续 [TWIST](./paper-twist.md) 运动跟踪奖励与 GMR 数据链，把「全身模仿先验」推进到 **视觉 loco-manipulation**。

## 流程总览

```mermaid
flowchart TB
  subgraph stage1 [Stage 1: 通用 Keypoint Tracker]
    mocap["人类动作<br/>AMASS + OMOMO → GMR"]
    tea_m["Motion Tracker 教师<br/>未来 2s 参考 + 特权本体"]
    stu_k["Keypoint Tracker 学生<br/>本体 + c_kp（root+5点）"]
    mocap --> tea_m -->|DAgger| stu_k
  end
  subgraph stage2 [Stage 2: 任务 Keypoint Generator]
    tea_g["State 教师<br/>特权物体状态 + 本体 → c_kp"]
    stu_v["Vision 学生<br/>深度 + 本体 → c_kp"]
    tea_g -->|蒸馏| stu_v
  end
  subgraph deploy [零样本真机]
    depth["Egocentric Depth"]
    tasks["Push / Lift / Kick / Dribble"]
    depth --> stu_v --> stu_k --> tasks
  end
  stu_k --> stu_v
```

## 核心机制（归纳）

### 低层：Motion → Keypoint 蒸馏

- **教师 motion tracker：** 输入 **未来 2 s** 全身参考 + 足端接触力等特权信息；PPO + [TWIST](./paper-twist.md) 同族 $r_{\mathrm{motion}}$（跟踪 + 抖动/滑步惩罚）；世界系 body 位置与 root 速度跟踪。
- **学生 keypoint tracker：** 仅 **本体 + 即时关键点命令** $c^{\mathrm{kp}}_t$；**DAgger** 从教师 rollout 学习。
- **命令形式：** root 位置误差 + 5 个关键点相对 root 的误差（头、双手、双足）—— compact 但可表达 push-with-feet / shoulder 等全身策略。
- **消融：** 无蒸馏时 tracker 可跟点但 **不够类人**；仅 3 关键点接口表达力不足（项目页对比）。

### 高层：State → Depth Visuomotor 蒸馏

- **教师：** 拼接 **物体状态** 与本体，PPO 优化任务奖励（如 $R_{\mathrm{approach}}=\exp(-0.1d)$、$R_{\mathrm{forward}}$ 奖励物体前进）。
- **学生：** **egocentric depth + proprioception**；仿真中对 depth **heavy masking** 逼近真机传感器噪声（Fig. 8 visual gap）。
- **动机：** 直接 visual RL 探索慢、信息部分可观测；特权教师先解任务再蒸馏视觉。

### 训练稳定器

| 技巧 | 作用 |
|------|------|
| 低层训时 **命令噪声** | 适应高层 RL 探索产生的非理想 keypoint |
| 高层动作 **HMS clip** | 防止命令超出人类动作统计、低层不可跟踪 |
| 深度 **masking DR** | 缩小 visual sim2real gap |

## 实验与评测

### 真机任务（论文 / 项目页）

| 任务 | 要点 |
|------|------|
| **Lift Box** | 0.5 kg 抬至约 1 m；含失败恢复 |
| **Push Box** | 3.8 kg 大箱；手/肩/脚/双手多种接触 |
| **Kick / Dribble Ball** | 足球盘带与踢球；gentle kick、碰撞恢复 |
| **户外泛化** | 光照、地面、地点变化下 push 仍稳定 |

### 开源状态（GitHub）

- **已发布：** Sim2Sim 管线、真机任务 checkpoints（`sim2sim.py --task kick_ball|kick_box|push_box|lift_box`）。
- **待发布：** 低/高层训练代码、Sim2Real 全流程（README：论文接收后全面开源）。

## 与其他工作对比

| 方法 | 全身 dex | Loco-manip | 视觉策略 | 与 VisualMimic 的关键路线差异 |
|------|:--------:|:----------:|:--------:|------|
| [TWIST](./paper-twist.md) | ✓ | ✓ | ✗ | 同作者线；无第一视角视觉策略，VisualMimic 复用其低层 $r_{\mathrm{motion}}$ 奖励与 GMR 数据链，拓展分层关键点接口 + depth 高层 |
| [VideoMimic](./videomimic.md) | ✗ | ✗ | ✓ | 有视觉策略，但偏环境交互（坐、爬梯），缺乏全身物体操作与 loco-manipulation |
| Hitter | ✗ | ✓ | ✗ | 具备 loco-manipulation，但缺视觉策略与全身灵巧度（论文 Table I） |
| [ResMimic](./paper-resmimic.md) | ✓ | ✓ | ✗ | GMT + 残差 loco-manipulation，依赖 OptiTrack 配对人–物 MoCap 轨迹；VisualMimic 无需配对人–物数据，仅用轻量 shaping 奖励 |
| [VIRAL](./paper-viral-humanoid-visual-sim2real.md) | ✓ | ✓ | ✓ | 采用规模化 RGB 蒸馏 + WBC API；VisualMimic 使用 egocentric depth（heavy masking DR）+ root 与 5 关键点窄接口 |
| [DreamMimic](./paper-dreammimic.md) | — | — | ✓ | 采用 RSSM + PCG 仿真视觉学生，尚无真机实验；VisualMimic 已完成零样本真机与户外泛化 |
| **VisualMimic** | ✓ | ✓ | ✓ | 同时满足全身灵巧度、loco-manipulation 与第一视角深度视觉策略 |

## 结论

**VisualMimic 的核心不是视觉策略本身，而是 root + 5 关键点这条窄接口：它把「任务无关的全身跟踪」与「任务专用的视觉决策」切开，低层训一次多任务复用，高层只需在低维命令空间里探索。**

- 真正起作用的是双段蒸馏 + 窄命令接口：低层由 motion tracker 教师经 DAgger 蒸馏出 keypoint tracker，高层由特权物体状态教师蒸馏出 depth visuomotor 学生；消融显示无蒸馏时 tracker 能跟点但不够类人，仅 3 关键点的接口则表达力不足。
- 三个训练稳定器才是把两段真正接起来的胶水：低层训练加命令噪声以容忍高层的非理想探索，高层动作做 HMS clip 防止命令超出人类动作统计，深度 masking 缩小 visual sim2real gap。
- 成本优势在数据侧：任务奖励只需 approach / forward progress 等轻量 shaping，无需配对人–物 MoCap，与 [ResMimic](./paper-resmimic.md) 等依赖 OptiTrack 人–物轨迹的路线形成对照。
- 边界同样来自这套设计：学生依赖 depth 而非 RGB，换传感模态需重做 visual gap 处理（与 [VIRAL](./paper-viral-humanoid-visual-sim2real.md) 的 RGB 大规模蒸馏不同）；HMS clip 会抑制极端非人形接触策略。
- 复现的主要阻碍是开源节奏：截至入库仅放出 Sim2Sim 管线与真机任务 checkpoint，低/高层训练代码与 Sim2Real 全流程待论文接收后发布。

## 常见误区或局限

- **深度而非 RGB：** 学生策略依赖 **depth**；更换传感模态需重新做 visual gap 处理，与 [VIRAL](./paper-viral-humanoid-visual-sim2real.md) 的 RGB 大规模蒸馏路线不同。
- **低层先验边界：** HMS clip 假设高层探索应留在人类动作统计内；极端非人形接触策略可能被抑制。
- **代码未全开源：** 截至入库日仅 Sim2Sim + checkpoint；复现完整训练链需等待后续发布。

## 源码运行时序图

入口命令（官方仅开源 Sim2Sim 推理管线，README 写 `--task`，代码实际参数为 `--task_name`）：`cd sim2sim && python sim2sim.py --task_name kick_ball`（可选 `kick_box` / `push_box` / `lift_box`，加 `--record_video` 录制 mp4）。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as sim2sim.py main_sim
  participant Ctl as RealTimePolicyController
  participant Pol as TorchScript 策略 checkpoints
  participant Cam as update_depth_buffer
  participant Mj as MuJoCo MjModel MjData
  participant View as mujoco.viewer 被动窗口
  CLI->>Ctl: 按 task_name 构造控制器
  Ctl->>Pol: torch.jit.load checkpoints/task_name.pt
  Ctl->>Mj: 加载 asset/g1/task_name.xml 并设 timestep 0.001
  Ctl->>View: launch_passive 并 reset 到默认状态
  loop 每个仿真步 1 kHz
    Ctl->>Mj: extract_data 读关节位姿 速度 与 IMU 传感器
    Ctl->>Cam: 每 5 步渲染 d435_camera 深度并缩放到 80x45
    Cam-->>Ctl: 返回 2 帧深度缓冲 取最新一帧
    opt 每 20 步 即 50 Hz 策略步
      Ctl->>Pol: 拼接 深度 + 高层本体历史 + 低层本体历史 前向
      Pol-->>Ctl: 输出 18 维高层关键点命令 + 23 维低层关节动作
    end
    Ctl->>Mj: 低层动作 x0.5 + 默认姿态 经 PD 算力矩并截断 写入 data.ctrl 后 mj_step
  end
  Ctl->>View: sync 相机跟随 pelvis 并可写 mp4
```

图依据：`visualmimic/VisualMimic@57643cc`（2026-12-07 核对），通读了 `README.md` 与唯一的代码文件 `sim2sim/sim2sim.py`（`RealTimePolicyController`、`update_depth_buffer`、`process_depth_image`），并核对了仓库文件清单（含 `checkpoints/*.pt` 与 `asset/g1/*.xml`）。仓库未含低层 / 高层训练代码与 Sim2Real 管线（README Release Progress 未勾选），故图只描绘 Sim2Sim 推理；本次未下载运行权重，部署于真机的路径不在此图内。

## 工程实践

- **高低层解耦训练与真机零样本迁移：** 先以大规模人类动作经 PPO 训练任务无关的低层关键点跟踪器并冻结，再由特权状态教师经 DAgger 蒸馏至机载 egocentric 深度视觉高层，实机迁移需做深度空洞与延迟随机化。

## 关联页面
- [强化学习](../methods/reinforcement-learning.md) — 沿教师到视觉学生的训练链路理解深度输入和全身跟踪。
- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
- 任务语境：[loco-manipulation.md](../tasks/loco-manipulation.md)
- 运动跟踪同族：[paper-twist.md](./paper-twist.md)
- 视觉环境交互对照：[videomimic.md](./videomimic.md)
- GMT/残差 loco-manip 对照：[paper-resmimic.md](./paper-resmimic.md)
- 规模化 RGB sim2real 对照：[paper-viral-humanoid-visual-sim2real.md](./paper-viral-humanoid-visual-sim2real.md)
- 世界模型辅助蒸馏对照：[DreamMimic](./paper-dreammimic.md) — RSSM+PCG 仿真视觉学生；无真机、代码 Coming soon
- 高精度人–地形 4D 对照：[EgoHTR](./paper-egohtr.md) — 论证单目全局误差常超 foothold 0.1 m 容忍窗
- 接触位姿保持的视频重定向对照：[VICAR](./paper-vicar-contact-aware-video-imitation.md) — 将全局接触 anchor、末端速度与避障纳入两阶段重定向
- Sim2Real 概念：[sim2real.md](../concepts/sim2real.md)

## 参考来源

- [visualmimic_arxiv_2509_20322.md](../../sources/papers/visualmimic_arxiv_2509_20322.md) — arXiv 一手策展摘录
- [humanoid_pnb_visualmimic.md](../../sources/papers/humanoid_pnb_visualmimic.md) — Paper Notebooks progress 锚点
- [visualmimic.md](../../sources/repos/visualmimic.md) — GitHub 仓库归档
- [visualmimic-github-io.md](../../sources/sites/visualmimic-github-io.md) — 项目页归档
- 论文：<https://arxiv.org/abs/2509.20322>

## 推荐继续阅读

- 项目页：<https://visualmimic.github.io/>
- GitHub：<https://github.com/visualmimic/VisualMimic>
- [TWIST](./paper-twist.md) — 同作者全身运动跟踪与 GMR 数据链
- [ResMimic](./paper-resmimic.md) — GMT+残差 loco-manipulation 对照轴
- [Paper Notebooks 04 分类](../overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)
