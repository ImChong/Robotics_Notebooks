---
type: entity
project_id: end-to-end-deep-visuomotor-policies
tags: [paper, guided-policy-search, manipulation, reinforcement-learning, berkeley]
status: complete
updated: 2026-12-25
arxiv: '1504.00702'
code: https://github.com/cbfinn/gps
original:
  - ../../sources/papers/deep_visuomotor_policies_arxiv_1504_00702.md
sources:
  - ../../sources/papers/deep_visuomotor_policies_arxiv_1504_00702.md
related:
  - ../overview/robot-learning-foundations-11-papers.md
  - ./paper-dave2-end-to-end-driving.md
summary: "用训练时可获得的完整状态进行局部轨迹优化，将控制知识转移给仅依赖视觉观测的 CNN 策略，输出 PR2 effort 接口的前馈电机电压，近似代表力矩而非闭环力矩控制。"
---

# Deep Visuomotor Policies：GPS 联合学习视觉与力矩

*End-to-End Training of Deep Visuomotor Policies*（[arXiv:1504.00702](https://arxiv.org/abs/1504.00702)）。

## 一句话定义

用训练时可获得的完整状态进行局部轨迹优化，将控制知识转移给仅依赖视觉观测的 CNN 策略，实现直接预测机器人电机力矩。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GPS | Guided Policy Search | 轨迹优化与监督式策略学习的交替过程 |
| BADMM | Bregman Alternating Direction Method of Multipliers | 论文的受约束交替优化框架 |
| CNN | Convolutional Neural Network | 视觉到动作策略表示 |
| LQG | Linear Quadratic Gaussian | 局部线性高斯控制器优化 |

## 为什么重要

该工作把视觉编码和真实动作控制联合训练，而非先固定视觉模型再单独学习控制器，是后续 visuomotor policy 的重要奠基研究。

## 核心信息

| 项目 | 内容 |
|---|---|
| 原始论文 | [arXiv:1504.00702](https://arxiv.org/abs/1504.00702) |
| 研究机构 | 加利福尼亚大学伯克利分校（UC Berkeley） |
| 原文复核状态 | **已阅读原始论文全文（含方法与实验，附录情况见来源归档）** |

## 核心原理

局部线性高斯控制器借助训练时完整状态和少量真实轨迹，用局部动力学拟合、KL 信赖域与轨迹优化获得监督信号；BADMM 在局部控制器和全局 CNN 策略之间协调动作分布。部署策略只用视觉/传感器观测映射到低层力矩。

## 流程总览

```mermaid
flowchart LR
  A["真实机器人轨迹样本"] --> B["拟合局部动力学"]
  B --> C["KL 约束轨迹优化"]
  C --> D["局部线性高斯控制器"]
  D --> E["监督训练视觉 CNN 策略"]
  E --> F["图像与观测到电机力矩"]
  F --> A
```

## 工程实践

区分训练阶段额外状态估计与部署阶段可见输入；比较固定视觉特征与端到端联合训练。官方相关 GPS 仓库为旧环境的算法重实现，可从 `gps_main.py` 的示例实验运行，但与论文原始真机全配置不可直接画等号。

## 源码运行时序图

以下是**关联 GPS 重实现仓库**的实际入口与调用次序，不等于原论文的完整训练设置。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as gps_main.py
  participant Main as GPSMain.run
  participant Agent as agent
  participant Algo as AlgorithmBADMM
  CLI->>Main: 读取实验 hyperparams 并运行
  loop 每轮迭代
    Main->>Agent: _take_sample / get_samples
    Agent-->>Main: SampleList
    Main->>Algo: _take_iteration / iteration(sample_lists)
    Algo->>Algo: _update_dynamics 与 _update_step_size
    loop BADMM 内循环
      Algo->>Algo: _update_policy / _update_policy_fit
      Algo->>Algo: _policy_dual_step / _update_trajectories
    end
    Algo-->>Main: 更新算法状态
  end
```

源码阅读：`python/gps/gps_main.py`、`python/gps/algorithm/algorithm_badmm.py`，CLI 示例见 [官方文档](https://github.com/cbfinn/gps/blob/master/docs/index.md)。

## 实验与评测

JMLR 论文在 PR2 上测试挂衣架、形状分类、玩具锤子、拧瓶盖等任务，并有模拟与固定视觉特征的对照。Table 4 中四项测试轨迹数为 156、171、240、288，注意它们是测试样本数而非成功率。论文报告约 3–4 小时总训练墙钟时间；Appendix B.2 明确说明实际执行接口是 effort/前馈电机电压，不是闭环 torque control。

## 结论

**本研究的定位：用训练时可获得的完整状态进行局部轨迹优化，将控制知识转移给仅依赖视觉观测的 CNN 策略，实现直接预测机器人电机力矩。**

1. 训练时允许 privileged full state 可以降低真实轨迹优化的样本需求。
2. 部署时的感知到力矩映射仍可保持端到端。
3. GPS 的局部控制器与全局策略承担不同训练角色，不能简单称为纯 BC。
4. 固定视觉编码 vs 联合训练是本论文的重要实验对照。
5. 跨场景遮挡和强视觉干扰仍是主要局限。

## 局限与风险

训练需要能够估计完整状态；论文自身指出对显著偏离训练视觉分布的遮挡/背景变化泛化不足。关联仓库采用 Python 2.7 与早期生态，不代表当前 ROS2/GPU 环境可一键运行。

## 与其他工作对比

[DAVE-2](./paper-dave2-end-to-end-driving.md) 直接监督回归驾驶员转向，[本工作](./paper-deep-visuomotor-policies.md) 还使用局部轨迹优化产生监督；[Diffusion Policy](./paper-diffusion-policy.md) 则生成动作 chunk 的条件分布。

## 关联页面

- [DAVE-2](./paper-dave2-end-to-end-driving.md)
- [Diffusion Policy](./paper-diffusion-policy.md)
- [11 篇历史阅读路线](../overview/robot-learning-foundations-11-papers.md)
- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md) — 局部控制器利用训练时完整状态与动力学拟合生成策略监督。
- [Manipulation](../tasks/manipulation.md) — PR2 的挂衣架、拧瓶盖等实验属于视觉操作任务，执行接口须按论文附录解释。

## 2026-12-25 基础文献复核

正式版 [JMLR 17(39), 1–40](https://www.jmlr.org/papers/v17/15-522.html)（2016）已取得，和既有 arXiv:1504.00702v5 档案统一在本页。训练时用局部轨迹优化器与完整状态的特权信息指导视觉策略；部署 CNN 不运行该局部优化器。JMLR 原版真实 PR2 任务不能泛化成现代关节控制频率或任意机器人的成功率。

## 参考来源

- [论文核验与阅读归档](../../sources/papers/deep_visuomotor_policies_arxiv_1504_00702.md)
- [GPS 官方仓库核查](../../sources/repos/gps-guided-policy-search.md)
- [arXiv 官方原文](https://arxiv.org/abs/1504.00702)

## 推荐继续阅读

- [官方相关一手资源](https://www.jmlr.org/papers/v17/15-522.html)
