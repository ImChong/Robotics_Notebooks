---
type: entity
tags: [paper, thesis, mpc, locomotion, quadruped, mit, control]
status: complete
updated: 2026-12-15
venue: "MIT PhD Thesis 2020"
related:
  - ./paper-extracting-legged-locomotion-heuristics-rpc.md
  - ./paper-robust-autonomous-navigation-mini-cheetah-vision.md
  - ./paper-wbic-mpc-mini-cheetah.md
  - ./mit-mini-cheetah.md
  - ../methods/model-predictive-control.md
sources:
  - ../../sources/papers/bledt_rpc_thesis_mit_2020.md
  - ../../sources/blogs/robot_daycare_mini_cheetah_2019.md
summary: "Bledt MIT 博士论文（2020）：Regularized Predictive Control（RPC）框架——用正则启发式增强动态腿足鲁棒预测控制。"
original:
  - ../../sources/papers/bledt_rpc_thesis_mit_2020.md
---

# Regularized Predictive Control Framework（Bledt Thesis）

## 一句话定义

**Gerardo Bledt（MIT，2020 博士论文，[dspace:1721.1/125485](https://dspace.mit.edu/handle/1721.1/125485)）** 系统提出 **Regularized Predictive Control（RPC）**：在预测控制中引入可设计、可适应的**正则启发式**，提升动态腿足在模型简化与参数不确定下的鲁棒性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RPC | Regularized Predictive Control | 本文框架名 |
| MPC | Model Predictive Control | RPC 的预测控制母体 |
| WBIC | Whole-Body Impulse Control | 常与 RPC 组成导航系统下层 |
| SRBD | Single Rigid Body Dynamics | 简化模型来源之一 |
| TO | Trajectory Optimization | 相关离线探索工具 |

## 为什么重要

- 给 Mini Cheetah「模型基控制调参痛苦」一个方法论出口：启发式可提取、可在线适应。
- 直接支撑 [ICRA 2020 启发式提取](./paper-extracting-legged-locomotion-heuristics-rpc.md) 与 [IROS 2020 Vision 导航](./paper-robust-autonomous-navigation-mini-cheetah-vision.md)。
- 在博文论文清单中作为 RPC 线的总纲。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 麻省理工（MIT） |
| **类型** | PhD dissertation |
| **开源** | PDF 公开；[MIT 平台仿真源码](../../sources/repos/cheetah-software.md)可查，未定位论文 RPC 求解器全部实现 |

## 核心原理

- 预测控制性能强依赖代价与启发式；手工调参难且不可迁移。
- RPC：把正则项/启发式当作一等公民——离线探索 → 提取简单模型 → 在线适应。
- 目标：在不牺牲物理直觉的前提下逼近复杂动力学、吸收模型误差。

第 3 章将机体状态、足端及地面反力放在同一预测时域求解；接触序列来自步态调度器。附录 B 列出接触期间足端静止、运动学、法向力和摩擦锥近似等约束。第 4 章以较弱的离线实时约束搜集求解结果，筛选状态与命令同目标量的关联，再用紧凑模型拟合，并在上线前检查相关性是否来自收集分布。

### 方法流程图

```mermaid
flowchart LR
    A["离线轨迹优化与探索"] --> B["提取简单动力学模型与正则启发式"]
    B --> C["在线适应接入 MPC 代价函数"]
    S["步态调度和状态估计"] --> C
    C --> D["联合输出足位与地面反力"]
    D --> E["按当前接触相位插值、送下层执行"]
```

## 源码运行时序图

**不适用**。已核对[论文所引平台源码归档](../../sources/repos/cheetah-software.md)。在固定提交中，`FSM_State.cpp` 保留指向 `runRegularizedPredictiveController` 的分支，仓库未提供该方法的函数体，无法画出论文 RPC 求解器的实际运行时序。

## 工程实践

| 项 | 建议 |
|----|------|
| 阅读顺序 | 本论著章节结构 → ICRA 2020 启发式短文 → Vision 导航系统文 |
| 实现 | 在现有 MPC 代价上增加可辨识正则，而非推倒重来 |
| 第 5 章实现 | 预测离散时刻对齐下一次触地/离地，补偿估计到求解完成的延迟，并对不定期返回的解进行滤波 |
| 验证 | 分开统计外环求解时间和内环执行频率，记录过渡时延峰值 |

## 评测

| 维度 | 要点 |
|------|------|
| 平台语境 | Mini Cheetah 动态 locomotion |
| 第 6 章 | 图 6-1 比较逐步加入正则启发式后的运动包络；后续展示多步态、粗糙地形、模型偏差与冲击扰动 |
| 求解时间 | 图 6-13 短时站立约 5.5 ms，稳定快步约 120 Hz，起步瞬间可达 20 ms |
| 第 7 章 | 双足扩展为仿真个例；实机抗扰证据来自 Mini Cheetah |

## 结论

**总判：** Bledt 论文是 Mini Cheetah **RPC 控制哲学**的长文定义；短会论文是可执行摘要。

- 真影响：正则启发式可系统提取与适应。
- 次要代价：离线探索成本；启发式仍可能过拟合仿真。
- 部署：与 WBIC 叠用做导航/高动态，见系统论文。

## 与其他工作对比

| 对照对象 | 差异要点 |
|----------|----------|
| [ICRA 2020 启发式提取](./paper-extracting-legged-locomotion-heuristics-rpc.md) | 本论著是 RPC 控制哲学的长文定义；ICRA 短文是可执行摘要/落地说明 |
| [WBIC + MPC](./paper-wbic-mpc-mini-cheetah.md) | WBIC+MPC 提供分层控制内核；RPC 在其代价上叠加可提取、可在线适应的正则启发式 |
| [IROS 2020 Vision 导航](./paper-robust-autonomous-navigation-mini-cheetah-vision.md) | 导航系统文把 RPC+WBIC 接入视觉闭环，是 RPC 线的系统级验证 |

## 局限与风险

- 学位论文篇幅长，工程上优先读 ICRA 短文落地。
- 接触仍由外部步态调度器给出。简化刚体模型和仿真中的双足扩展不能证明真实人形控制性能。

## 关联页面

- [Extracting heuristics](./paper-extracting-legged-locomotion-heuristics-rpc.md)
- [Robust navigation](./paper-robust-autonomous-navigation-mini-cheetah-vision.md)
- [WBIC+MPC](./paper-wbic-mpc-mini-cheetah.md)
- [MIT Mini Cheetah](./mit-mini-cheetah.md)
- [Model Predictive Control (MPC，模型预测控制)](../methods/model-predictive-control.md) — RPC 在预测控制代价与启发式上做正则化，先理解滚动时域的优化/执行分工。
- [Locomotion](../tasks/locomotion.md) — 动态腿足的稳定性、抗扰与在线适应构成控制框架的任务评价背景。

## 参考来源

- [论文归档](../../sources/papers/bledt_rpc_thesis_mit_2020.md)
- [博文清单](../../sources/blogs/robot_daycare_mini_cheetah_2019.md)

## 推荐继续阅读

- DSpace：<https://dspace.mit.edu/handle/1721.1/125485>
