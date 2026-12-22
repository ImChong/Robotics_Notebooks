# Robotics_Notebooks

**语言 / Language：** [简体中文](README.md) | [English](README.en.md)

机器人技术栈知识库 / Robotics research and engineering wiki.

[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live-brightgreen?logo=github)](https://imchong.github.io/Robotics_Notebooks/)
[![Deploy GitHub Pages](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/pages.yml/badge.svg)](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/pages.yml)
[![Wiki Lint](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/lint.yml/badge.svg)](https://github.com/ImChong/Robotics_Notebooks/actions/workflows/lint.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Knowledge Graph](https://img.shields.io/endpoint?url=https%3A%2F%2Fimchong.github.io%2FRobotics_Notebooks%2Fexports%2Fgraph-badge.json&cacheSeconds=3600)](https://imchong.github.io/Robotics_Notebooks/graph.html)

---

## 在线演示

[![站点演示：查找 VLA 学习路线、搜索知识页、核对问答引用、查看图谱节点并旋转缩放 3D 地形](media/site-demo.gif)](https://imchong.github.io/Robotics_Notebooks/)

- 在**首页**点击「探索入口」，按研究方向、公司或实验室浏览路线。点击「项目查询」可跳到搜索框，输入关键词即可查找知识页。点击「知识图谱」可直接打开完整图谱。[打开在线站点](https://imchong.github.io/Robotics_Notebooks/)
- **AI 知识问答**从右下角的聊天按钮打开。输入问题或选择示例问题，再展开引用摘录或打开对应知识页。动图演示站内检索返回的知识库摘录。
- **知识图谱**用节点表示知识页、颜色区分技术社区、连线表示页面互链。悬停节点看简介，点击节点可在详情侧栏查看连接数和相关节点，并打开知识页。在顶部工具栏可切换「2D」「3D 地形」和「3D 立体」。2D 平面支持拖拽平移和滚轮缩放。3D 地形的山峰高度反映节点连接度，拖动空白处可旋转，滚轮可缩放，也可在「参数」中调整山峰高度和视角。[打开知识图谱](https://imchong.github.io/Robotics_Notebooks/graph.html)

---

## 适合谁

想系统学人形机器人运动控制 / 强化学习 / 模仿学习，并一路看懂 Physical AI（VLA、世界模型、真机部署），有一定编程基础（Python / C++）与本科数学基础。

从[运动控制与物理智能主路线](roadmap/motion-control.md)开始。只有电脑、已有策略、已有控制器或能用实机，都可以按[现有条件](roadmap/motion-control.md#equipment-start)选第一项实验。遇到具体问题时，从 [38 条纵深路线](roadmap/README.md)里选一条，带着对照结果回到主线。

---

## 这个项目是什么

`Robotics_Notebooks` 是一个**机器人工程知识库**，不是资源收集箱。它把机器人技术栈拆成互联的知识页面——每个概念解释清楚是什么、为什么重要、和哪些概念相关。

**不是**：教科书（不系统讲理论）、笔记堆（有结构和依赖关系）、工具文档。

---

## 从哪里开始

| 你的目标 | 入口 |
|---------|------|
| 可视化探索知识图谱 | [知识图谱](https://imchong.github.io/Robotics_Notebooks/graph.html) |
| 有一条路线照着走 | [运动控制 → 物理智能全栈成长路线](roadmap/motion-control.md) |
| 跟一次失败回放选课 | [项目导读 · 7 章](https://imchong.github.io/Robotics_Notebooks/roadmap.html?id=roadmap-motion-control#project-video) · [原版逐级讲解 · 24 章](roadmap/motion-control.md#roadmap-video) |
| 在 CPU 上动手 | [步行、控制对照和取物](examples/roadmap/README.md) · [从标定、止滑或双机会车开始](examples/roadmap/README.md#elective-labs) |
| 核对先修和结业条件 | [M00–M12 模块表](roadmap/motion-control.md#module-map) · [五级验收](roadmap/motion-control.md#practice-evidence) · [把纵深成果带回主线](roadmap/motion-control.md#return-work) |
| 按问题选方向 | [38 条纵深，237 个阶段](roadmap/README.md) · [起步、任务选读与研究复现](roadmap/README.md#reading-levels) |
| 从零学 PCB 设计，做机器人驱动板 / 传感器板 / 主控板 | [PCB 设计（PCB Design）](roadmap/depth-pcb-design.md) |
| 用遥操作采集数据并实时操控人形（含全身 + 手指） | [遥操作（Teleoperation）](roadmap/depth-teleoperation.md) |
| 用惯导与足接触估计速度，检验滑移对控制的影响 | [状态估计与多传感器融合（State Estimation）](roadmap/depth-state-estimation.md) |
| 生成避障轨迹，检查时序、跟踪与重规划 | [运动规划与轨迹生成（Motion Planning）](roadmap/depth-motion-planning.md) |
| 让火箭自主返回并精确竖直着陆 | [火箭回收控制（Rocket Landing）](roadmap/depth-rocket-landing.md) |
| 设计力矩控制关节电机 | [力矩电机设计（Torque Motor Design）](roadmap/depth-torque-motor-design.md) |
| 学传统模型控制（MPC/WBC）| [传统控制（Classical Control）](roadmap/depth-classical-control.md) |
| 设计人形整机硬件（机械 + 电气 + 通信） | [整机硬件（Humanoid Hardware）](roadmap/depth-humanoid-hardware-design.md) |
| 从 CAD 建出物理可信的机器人仿真资产与数字孪生 | [机器人建模与数字孪生（Robot Modeling & Digital Twin）](roadmap/depth-robot-modeling-digital-twin.md) |
| 检查控制时限、指令过期、保护接管与版本回退 | [机器人实时系统与部署工程（Real-Time Systems and Deployment）](roadmap/depth-realtime-systems.md) |
| 学安全控制（CLF/CBF）| [安全控制（Safe Control）](roadmap/depth-safe-control.md) |
| 让研发闭环自己变强（递归自我改进） | [递归自我改进（RSI）](roadmap/depth-rsi.md) |
| 做接触丰富的操作任务 | [接触操作（Contact Manipulation）](roadmap/depth-contact-manipulation.md) |
| 让机器人自主从 A 到 B | [导航（Navigation）](roadmap/depth-navigation.md) |
| 给策略挑网络结构（骨干 / 动作头 / 多模态基座） | [模型架构（Model Architecture）](roadmap/depth-model-architecture.md) |
| 让多台机器人物理协同搬运、互作用或大规模部署 | [双/多机器人协作（Multi-Robot Collaboration）](roadmap/depth-multi-robot-collaboration.md) |
| 学模仿学习与技能迁移 | [模仿学习（Imitation Learning）](roadmap/depth-imitation-learning.md) |
| 用强化学习做运动控制 | [强化学习运动控制（RL Locomotion）](roadmap/depth-rl-locomotion.md) |
| 让机器人边走边动手 | [移动操作（Loco-Manipulation）](roadmap/depth-loco-manipulation.md) |
| 让机器人追球射门打比赛 | [人形足球（Humanoid Soccer）](roadmap/depth-humanoid-soccer.md) |
| 把人体/动物动作变成人形或四足参考轨迹 | [动作重定向（Motion Retargeting）](roadmap/depth-motion-retargeting.md) |
| 让自主赛车系统掌握抓地（不漂移）圈速优化与极限漂移控制 | [AI 竞速赛车（Autonomous Car Racing）](roadmap/depth-car-racing.md) |
| 让一群人形同台跳舞变队形炫技 | [人形群控展演（Swarm Performance）](roadmap/depth-humanoid-swarm-performance.md) |
| 让高推重比四旋翼凭机载感知与 RL/规划高速飞越门框赛道 | [AI 竞速无人机（Autonomous Drone Racing）](roadmap/depth-drone-racing.md) |
| 让一个策略适配不同本体（换夹爪 / 换机型 / 换形态） | [跨本体迁移（Cross-Embodiment）](roadmap/depth-cross-embodiment.md) |
| 让仿真训好的策略稳上真机 | [仿真到真机迁移（Sim2Real）](roadmap/depth-sim2real.md) |
| 让两台人形在擂台上对打 | [人形拳击（Humanoid Boxing）](roadmap/depth-humanoid-boxing.md) |
| 让机器人读完一条示范就会新任务 | [具身上下文学习（ICL）](roadmap/depth-icl.md) |
| 做人形全身行为基础模型 | [人形行为基础模型（BFM）](roadmap/depth-bfm.md) |
| 证明/证伪一个具身模型（含运控模型）到底好不好 | [具身测评（Embodied Evaluation）](roadmap/depth-embodied-eval.md) |
| 让机器人看地形越障 | [感知越障（Perceptive Locomotion）](roadmap/depth-perceptive-locomotion.md) |
| 让机器人用基础模型 + 执行框架自主规划、调用技能、核验结果与恢复 | [智能体机器人（Agentic Robotics）](roadmap/depth-agentic-robotics.md) |
| 用生成模型造人形动作 | [动作生成（Motion Generation）](roadmap/depth-motion-generation.md) |
| 理解从扩散去噪到流匹配的机器人动作策略 | [扩散与流匹配策略（Diffusion & Flow Matching）](roadmap/depth-robotics-diffusion-dit-flow.md) |
| 让机器人听懂指令干活 | [视觉-语言-动作模型（VLA）](roadmap/depth-vla.md) |
| 把真实世界变成可训练/可评测的仿真资产 | [真实到仿真（Real2Sim）](roadmap/depth-real2sim.md) |
| 为具身模型建一条可交付的数据供给管线 | [具身数据（Embodied Data）](roadmap/depth-embodied-data.md) |
| 让策略预知动作如何改变世界 | [世界-动作模型（WAM）](roadmap/depth-wam.md) |
| 浏览所有知识页 | [站点主题与全站导览](https://imchong.github.io/Robotics_Notebooks/hubs.html)（本地可运行 `make catalog` 生成 `catalog.md`） |
| 搜索特定概念 | [站点搜索](https://imchong.github.io/Robotics_Notebooks/) |

> 三十八条纵深路线按各方向**起点里程碑的历史顺序**排列（与首页按钮一致）：PCB 设计（Eisler 印制电路专利，1936）→ 遥操作（Goertz 主从机械手，1954）→ 状态估计与多传感器融合（卡尔曼滤波，1960） → 运动规划与轨迹生成（A* 搜索，1968） → 火箭回收控制（Apollo 登月舱动力下降制导，1969）→ 力矩电机设计（磁场定向控制 FOC，1971）→ 传统控制（ZMP 判据，1972）→ 整机硬件设计（WABOT-1 全尺寸人形整机，1973）→ 机器人建模与数字孪生（Orlandea ADAMS 多体动力学仿真，1973）→ 机器人实时系统与部署工程（Liu 与 Layland 实时调度，1973） → 安全控制（CLF，1983）→ 递归自我改进（EURISKO 自改启发式，1983）→ 接触操作（阻抗控制，1985）→ 导航（概率 SLAM，1986）→ 模型架构（反向传播，1986）→ 双/多机器人协作（多机器人闭链协同操作力学，ICRA 1987）→ 模仿学习（行为克隆，1988）→ 强化学习（Q-learning，1989）→ 移动操作（移动操作臂协调控制，1994）→ 人形足球（首届 RoboCup，1997）→ 动作重定向（Gleicher 动作重定向，1998）→ AI 竞速赛车（DARPA 无人车沙漠竞速挑战赛，2004）→ 人形群控展演（央视春晚 540 台 Alpha 1S 群舞，2016）→ AI 竞速无人机（首届 IROS 自主无人机竞速赛，2016）→ 跨本体迁移（Devin 等模块化多机器人策略迁移，ICRA 2017）→ 仿真到真机（域随机化 DR，2017）→ 人形拳击（MuJoCo 人形对抗自博弈，2017）→ 上下文学习（One-Shot Imitation Learning，NeurIPS 2017）→ 行为基础模型（DeepMimic 动作跟踪谱系，2018）→ 具身模型测评（RLBench 标准化视觉操作评测套件，2019）→ 感知越障（2020s 感知策略浪潮）→ 智能体机器人（SayCan 与 Code as Policies，2022）→ 动作生成（MDM 扩散动作生成，2022）→ 扩散与流匹配策略（Diffusion Policy，2023）→ 视觉–语言–动作（RT-2 确立 VLA，2023）→ 真实到仿真（3D Gaussian Splatting 规模化重建，2023）→ 具身数据（Open X-Embodiment 跨具身数据聚合，2023）→ 世界–动作模型（World Action Models 综述形式化，2026）。越靠前的方向理论积淀越深，越靠后的方向越依赖学习方法与算力。

---

## 许可证

本项目采用 [MIT License](LICENSE)。

想参与维护或补充页面？见 [CONTRIBUTING.md](CONTRIBUTING.md)。

[![Sources Coverage](https://img.shields.io/badge/sources覆盖率-100%25-green)](docs/checklists/tech-stack-next-phase-checklist-v31.md)

---

## ⭐ 星标趋势

[![星标趋势图](https://api.star-history.com/svg?repos=ImChong/Robotics_Notebooks&type=Date)](https://imchong.github.io/Robotics_Notebooks/star-history.html)

> 点击图表打开 [Plotly 交互版](https://imchong.github.io/Robotics_Notebooks/star-history.html)（可缩放、悬停查看数值；另可切换每日星数、节点数趋势、每日节点数、纵深数趋势）。GitHub README 不执行 JavaScript，因此这里展示静态预览图。
