---
type: entity
tags:
  - paper
  - humanoid
status: complete
original: ../../sources/papers/humit-low-latency-whole-body-teleop_arxiv_2610_29903.md
updated: 2026-12-12
arxiv: "2610.29903"
project_id: humit-low-latency-whole-body-teleop
project: https://xiaohu-art.github.io/Track/
code: https://github.com/xiaohu-art/Track
related:
  - ../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/papers/humit-low-latency-whole-body-teleop_arxiv_2610_29903.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md
summary: "HuMiT：基于紧凑参考跟踪的低延迟人形全身遥操作（arXiv:2610.29903）：控制器只接收根节点高度与速度，以及双腕、双踝四个关键点的当前 SE(3) 位姿；无需在线优化和未来参考，通信到策略输出延迟约 20 毫秒。"
---

# HuMiT：基于紧凑参考跟踪的低延迟人形全身遥操作 / HuMiT: Low-Latency Whole-Body Humanoid Teleoperation via Compact Reference Tracking

**HuMiT**（*HuMiT: Low-Latency Whole-Body Humanoid Teleoperation via Compact Reference Tracking*，[arXiv:2610.29903](https://arxiv.org/abs/2610.29903)）收录于 senlanke「具身运控lab」10-19–10-23 前沿论文动态（人形/四足）。本页以 [arXiv v1 全文](https://arxiv.org/pdf/2610.29903v1) 为准；周报仅为发现线索。

## 一句话定义

**HuMiT：基于紧凑参考跟踪的低延迟人形全身遥操作——控制器只接收根节点高度与速度，以及双腕、双踝四个关键点的当前 SE(3) 位姿；无需在线优化和未来参考，通信到策略输出延迟约 20 毫秒。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

- 周报所述待解决的问题：密集全身参考、未来帧条件和在线动作重定向会显著增加遥操作延迟。

## 流程总览

```mermaid
flowchart TD
    subgraph 离线训练
        CLIP["人体动作片段<br/>AMASS / LAFAN1 / BONES-SEED<br/>过滤 + 镜像增广"] --> IK["优化式 IK 重定向<br/>得到完整参考 g_full"]
        IK --> PPO["PPO 并行训练<br/>8192 环境 / Isaac Sim"]
        PPO --> ACT["Actor π<br/>仅观测 s_prop + g_cpt"]
        PPO --> CRIT["Critic<br/>观测 s_prop + s_priv + g_full"]
        IK --> RW["稠密跟踪奖励<br/>用 g_full 计算"]
        RW --> PPO
    end
    subgraph 在线部署
        VR["PICO 4 Ultra 头显 + 手柄 + 腿部 Tracker<br/>24 点 6DoF 骨架 约 80 Hz / Wi-Fi"] --> KP["提取手腕与脚踝 4 个关键点 SE(3)"]
        KP --> CAL["一次性尺度标定<br/>逐肢缩放系数 α_j"]
        CAL --> CRT["紧凑参考 CRT g_cpt<br/>根高度 + 根速度 + 4 关键点位姿"]
        CRT --> POLICY["训练好的 Actor π"]
        PROP["G1 本体感知 s_prop"] --> POLICY
        POLICY --> JOINT["关节偏移 a_t → q_target"]
        JOINT --> PD["PD 控制器 → 力矩<br/>Unitree G1 29 DoF"]
    end
    ACT -.部署.-> POLICY
```

图依据：论文 §IV-A–C / Fig.2

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.29903](https://arxiv.org/abs/2610.29903) · [PDF](https://arxiv.org/pdf/2610.29903) |
| **作者（arXiv）** | Liu Cao, Botian Xu, Ruoqu Chen, Jiajun Liu, Mingzhi Pei, Zihao Wang, Zhongyu Li, Mengdi Xu |
| **机构（论文首页）** | 清华大学、香港中文大学、中国人民大学 |
| **arXiv 评论栏** | 7 pages, 3 figures, 4 tables. Project page: this https URL |
| **开源** | 官方页链接 Track 训练扩展；当前 `motion.yaml` 与论文紧凑部署输入不完全相同，未见同仓在线 PICO 与真机部署端。 |
| **周报所述创新点** | 控制器只接收根节点高度与速度，以及双腕、双踝四个关键点的当前 SE(3) 位姿；无需在线优化和未来参考，通信到策略输出延迟约 20 毫秒。 |

## 源码运行时序图

固定 [Track 源码](https://github.com/xiaohu-art/Track/tree/ec9890bbcef3511229f0c2a0bb9ffc54c4ccc7fd)，只描述官方源码发布范围，不把示例训练配置等同 CRT 部署。未运行训练或真机。

```mermaid
sequenceDiagram
    participant E as active-adaptation 训练入口
    participant H as Track 插件与 motion.yaml
    participant M as MotionLibG1
    participant P as PPOPolicy
    E->>H: 发现 track 与 track_learning 入口，加载配置
    H->>M: 加载 motion clips，初始化自适应采样
    loop 仿真训练
        M-->>P: 提供状态与配置中的参考特征
        P-->>E: 产生关节位置动作并更新策略
    end
    E-->>E: play.py 回放并可导出 ONNX
```

## 工程实践

把运动捕捉帧、策略计算、执行器可见反应拆开计时；公开代码的 `cfg/task/motion.yaml` 在 policy 观测中保留多项参考，包括关节位置与速度。复现紧凑参考实验应先确定论文部署配置与对应检查点，而不是直接将此 YAML 用作等价替代。

## 实验与评测

同镜头光流协议比较的是操作者运动到机器人运动：Table II 的 SONIC、SONIC-LL、TWIST2、HuMiT 为 245、145、120、65 ms（HuMiT 16 对匹配峰值均值 83 ms）。约 20 ms 是通信到推理，不可相减得出精确执行器耗时。Table III 的紧凑跟踪在 AMASS/LAFAN1/BONES-SEED 达 87.6%/52.5%/96.2% 完整片段成功率；真机 Table IV 为单操作者、任务各 10 次，接球 2/10，水壶搬运 9/10。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [人形/四足周报技术地图](../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)，按方向浏览同期论文 |
| **开源** | 官方页链接 Track 训练扩展；当前 `motion.yaml` 与论文紧凑部署输入不完全相同，未见同仓在线 PICO 与真机部署端。 |

## 结论

**HuMiT：基于紧凑参考跟踪的低延迟人形全身遥操作。**

1. 纸面与源码已对照；真机复现仍需补齐上线感知、时序和检查点。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 局限与风险

受人和机器人的可达空间差异、参考追踪及视野限制；对照延迟依赖同一捕捉前端与作者缓冲设定。紧凑观测相对 HuMiT-Full 在 LAFAN1 成功率有下降；公开训练扩展不覆盖完整真机链。

## 关联页面

- [senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map](../overview/senlanke-weekly-2026-10-19-23-humanoid-quadruped-technology-map.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [humit-low-latency-whole-body-teleop_arxiv_2610_29903.md](../../sources/papers/humit-low-latency-whole-body-teleop_arxiv_2610_29903.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
- [arXiv:2610.29903](https://arxiv.org/abs/2610.29903)
- [arXiv PDF](https://arxiv.org/pdf/2610.29903)：已通读方法部分（实验与附录以略读为准）：摘要、§I–III、§IV Method（系统总览 / 人体动作到紧凑参考 / 全身跟踪策略与奖励、训练与部署）、§V 的延迟测量协议与基线设定


## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.29903)
