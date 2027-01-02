---
type: entity
project_id: joyai-sim
tags: [paper, jd, manipulation, robotic-data, real2sim, digital-twin, evaluation]
status: complete
updated: 2027-01-02
arxiv: "2606.16776"
project: "https://joyai-sim.github.io/"
summary: "京东 JoyAI-Sim（v1 名为 DataLadder）在数字孪生上对齐真机评测、筛查合成轨迹，并用仿真把人类视频转成机器人视角与动作数据。"
original: ../../sources/papers/joyai-sim-arxiv-2606-16776.md
sources:
  - ../../sources/papers/joyai-sim-arxiv-2606-16776.md
  - ../../sources/sites/joyai-sim.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/manipulation.md
  - ./paper-simplerenv-real2sim-eval.md
  - ./isaac-lab-arena.md
  - ./paper-sa-2604-13863-joyai-ra-0-1-a-foundation-model-for-robotic-auto.md
  - ./paper-real2worlds2real.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Peidong Liu"
  - "Yongce Liu"
  - "Songyan Guo"
  - "Fuyuan Ma"
  - "Zhihao Yuan"
  - "Ao Li"
  - "Zengjue Chen"
  - "Wenhao Li"
  - "Tianle Zhang"
  - "Mingyang Li"
  - "Jiale Zhang"
  - "Junzhe Xiong"
  - "Zhiyuan Xiang"
  - "Dafeng Chi"
  - "Yuzheng Zhuang"
  - "Liyi Luo"
  - "Wei Tan"
  - "Dongjiang Li"
  - "Nan Jiang"
  - "Yihang Li"
  - "Qingrong He"
  - "Jiaming Liang"
  - "Chen Cai"
  - "Mingxi Luo"
  - "Hui Zhang"
  - "Peng Hao"
  - "Song Wang"
  - "Ning Qiao"
  - "Yince Gao"
  - "Lei Kang"
  - "Junwu Xiong"
  - "Ruodai Li"
  - "Jiawei Li"
  - "Hui Shen"
  - "Yicheng Gong"
  - "Nan Duan"
  - "Liang Lin"
---

# JoyAI-Sim: A Simulation-Enabled Interconversion Toolchain for the Embodied Data Pyramid · 具身数据金字塔的仿真双向转换工具链

> 署名核对（2027-01-02）：[arXiv:2606.16776v3 作者元数据](https://arxiv.org/abs/2606.16776v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

JoyAI-Sim 用经校准的仿真连接真机、人类示范和策略评测：一个方向把真机任务变成可重复的数字孪生并做人审，另一个方向把第一人称演示转成受机器人约束的训练数据。DataLadder 是同一篇技术报告初稿的旧名。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| DDS | Data Distribution Service | 对齐真机与仿真的控制消息 |
| FSM | Finite State Machine | 按接近、抓取、搬运和释放等阶段合成轨迹 |
| IK | Inverse Kinematics | 从目标末端位姿求关节配置 |
| HF | Human Filtering | 操作者从第一人称检查并剔除不自然的合成轨迹 |
| RL | Reinforcement Learning | 训练仿真策略并采集补充轨迹 |

## 为什么重要

把三种不同的证据分开：场景看起来像真机，不意味着动作与评分一致；仿真中能做，不意味着动作自然；合成视频更真实，也不意味着重建后的接触力变得准确。工具链分别用控制与任务校准、模拟约束、人审和视觉增强处理这些问题。

## 核心机制

### 真机 → 仿真 → 人

用书房与客厅的桌面整理作为[机器人操作](../tasks/manipulation.md)任务，定义目标及评分，并对齐布局、机器人、传感和动作接口。双臂各 7 自由度，头部 RGB-D 和两个腕相机，30 Hz 同步记录及回放；统一 DDS 消息，保留准备、终止和复位边界。用目标容器局部坐标核验稳定放置，不只量末端误差。所有指定物体收妥且没有安全终止才算完整任务成功。由遥操作、FSM、IKFlow 或另行训练的 RL 策略产生候选，再把末端轨迹映射到人手可达空间，让操作者从第一视角发现不自然的接近、过渡或接触。

### 人 → 仿真 → 机器人

用 HaMeR 从第一人称视频恢复手姿线索，再按[机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)对齐目标本体，保留手腕、接近与抓放阶段等任务空间信息；重建或选取仿真场景资产。通过可达性、关节限位、碰撞、支撑/抓持及任务完成筛查，必要时修正、人工复核或剔除。合格回合可同步导出机器人状态、动作、相机、物体位姿及接触事件。保留仿真状态真值的同时，通过域随机化和 Cosmos Transfer 扩充视觉样本。原视频擦除人手后叠加机械臂是另一条视觉路径，不等同于构建了完整可执行数字孪生。

```mermaid
flowchart LR
  R["真机任务、动作日志与成功条件"] --> S["校准数字孪生"]
  S --> E["批量评测与真机抽检"]
  S --> C["生成仿真候选轨迹"]
  C --> F["映射人手空间并人工筛查"]
  F --> P["同步的机器人与人形轨迹"]
  H["人类第一人称视频"] --> M["手腕与抓放线索、场景"]
  M --> V["目标机器人仿真可行性检查"]
  V --> O["机器人动作、状态和渲染"]
  O --> A["域随机化与外观增强"]
```

## 工程实践

- 先冻结复位列表、相机标定、控制频率和成功条件，再逐轴扰动状态、布局、物体实例、背景、光照及指令。保留物体级错误、超时、安全停机和整局成功，不用单个数字代替失败诊断。
- 场景、具身、任务按 Isaac Lab Arena 组织；资产归一到 Isaac Sim 5.1。论文资产库为 300+ 细分类、53,661 个实例，**不代表完整库已开放下载**。
- 公开 GitHub 是项目静态站，核心仿真/训练源码未在给定公开材料找到。下图只对应固定提交的站点运行时，**不代表仿真执行**。

```mermaid
sequenceDiagram
  participant B as 浏览器
  participant J as site.js
  participant L as localStorage
  participant V as 回放视频
  B->>J: 加载项目页面
  J->>V: 静音并尝试播放反馈视频
  J->>L: 读取语言设置
  J->>B: 更新翻译和切换按钮
  J->>L: 保存语言设置
  V-->>J: loadedmetadata
  J->>V: 初始化时间位置并尝试播放
```

### 源码运行时序图

**不适用**：官方入口 https://github.com/JoyAI-Sim/JoyAI-Sim.github.io 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 评测与对比

| 实验 | 作者报告 | 如何解读 |
|---|---|---|
| 桌面整理 100 条真机轨迹复播 | 约 90% 复现相同的目标放置结果 | 固定动作日志的结果一致，不是闭环成功率 |
| 仿真 vs. 真机检查点 | Pearson 0.89；Spearman 0.78 | 支持在该任务上筛选候选，未证明可替代真机 |
| 吞吐与重复测量 | 8 GPU × 8 环境，128 vs. 40 回合/小时；成功率估计标准差 3.16% vs. 5.07% | 系统配置比，非硬件归一 |
| JoyAI-RA 训练数据消融 | 仅真机：仿真/真机 60%/60%；加 SimGen 80%/90%；再加人审 85%/95%；改加 RL 85%/90% | SimGen 为仿真遥操作、FSM、IKFlow；95% 不是仅用人类视频训练的结果 |

## 结论

适合把真机验证留给经仿真筛选的检查点，并把“动作做得到”和“动作是否合理”分开评价。在迁移到新场景时，先复核校准与成功条件，再做少量配对真机试验，而非照搬原文的相关性。

## 局限与风险

- 真机证据以书房与客厅整理及其配对设置为主；不能外推到任意具身、工具或任务。
- 人类视频里无法确定的深度、物体状态或接触关系可能需要补充信息和人工纠正。外观翻译也可能破坏标签对齐。
- 未开通云服务、未运行仿真或真机。静态网站、试用入口与完整可复现软件栈是三件不同的事。

## 关联页面与其他工作对比

- [SimplerEnv](./paper-simplerenv-real2sim-eval.md)同样重视让仿真测量接近真实策略表现；JoyAI-Sim 同时加入仿真轨迹的人审与人类演示转换。
- [Real2Worlds2Real](./paper-real2worlds2real.md)侧重构建与验证多种环境来训练策略；这里另以真机对齐的检查点评测为独立目标。
- [JoyAI-RA 0.1](./paper-sa-2604-13863-joyai-ra-0-1-a-foundation-model-for-robotic-auto.md)是策略模型报告；本文是评测与合成工具链，不共享论文身份。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对应第四层 sim↔real 评测校准（Pearson 0.89 / Spearman 0.78 的检查点排序对照）。

## 参考来源

- [论文全文与核对记录](../../sources/papers/joyai-sim-arxiv-2606-16776.md)
- [项目页、云服务与静态站源码核查](../../sources/sites/joyai-sim.md)

## 推荐继续阅读

用 [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)制定评测验收表，再看 [Isaac Lab Arena](./isaac-lab-arena.md)如何组织可交换的场景、具身和任务。
