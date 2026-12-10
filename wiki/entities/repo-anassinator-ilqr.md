---
type: entity
status: complete
project_id: repo-anassinator-ilqr
updated: '2026-12-10'
tags:
- repo
- github
summary: anassinator/ilqr 的独立仓库级详情；基于 Theano 自动微分或有限差分的 Python iLQR / 滚动时域非线性轨迹优化库。
code: https://github.com/anassinator/ilqr
repository_owner: anassinator
original:
- ../../sources/repos/repo-anassinator-ilqr.md
sources:
- ../../sources/repos/repo-anassinator-ilqr.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# ilqr 仓库详情 | anassinator/ilqr

## 一句话定义

`anassinator/ilqr` 是基于 Python 与 Theano 自动微分的迭代线性二次调节器（iLQR）轨迹优化库，支持一阶 iLQR、二阶 DDP 扩展以及滚动时域控制（MPC）封装。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| iLQR | Iterative Linear Quadratic Regulator | 迭代线性二次调节器，通过前向推演与反向 Riccati 递推迭代求局部最优轨迹 |
| DDP | Differential Dynamic Programming | 微分动态规划，在本库中通过 `hessians=True` 引入动力学二阶项实现 |
| MPC | Model Predictive Control | 模型预测控制，本库由 `RecedingHorizonController` 提供滚动时域生成器 |
| LQR | Linear Quadratic Regulator | 线性二次调节器，本库 `QRCost` 提供标准二次型状态/控制代价矩阵接口 |

## 为什么重要

在非线性机器人控制与教学实验中，手动推导复杂动力学和代价函数的 Jacobian 与 Hessian 极易出错。`anassinator/ilqr` 将 Yuval Tassa (IROS 2012) 的经典 iLQR 线搜索与 Levenberg-Marquardt 正则化调度封装为清晰的 Python 类接口，并同时提供 Theano 符号自动微分、批量图微分与数值有限差分三种后端，还附带倒立摆（`InvertedPendulumDynamics`）和车杆（`CartpoleDynamics`）等可运行案例，适合作为轻量级轨迹优化基线与算法教学参考。

## 核心机制与资料入口

核心求解器由 `ilqr/controller.py` 中的 `iLQR`（继承自 `BaseController`）和 `RecedingHorizonController` 构成：
- **动力学与代价抽象**：`ilqr/dynamics.py` 定义了抽象基类 `Dynamics`，派生出基于 `Theano` 符号表达式自动求导的 `AutoDiffDynamics` 与 `BatchAutoDiffDynamics`（通过 `ilqr/autodiff.py` 的 `jacobian_vector`、`batch_jacobian`、`hessian_vector` 编译 C/Python 函数），以及基于 `scipy.optimize.approx_fprime` 的 `FiniteDiffDynamics`。`ilqr/cost.py` 对应提供 `Cost`、`QRCost`、`AutoDiffCost`、`BatchAutoDiffCost` 和 `FiniteDiffCost`。此外还提供 `constrain` / `tensor_constrain` 用 `tanh` 将控制输入映射到上下界内。
- **迭代优化循环**：`iLQR.fit(x0, us_init)` 首先执行 `_forward_rollout` 计算名义状态轨迹 `xs`、转移 Jacobian（`F_x`, `F_u`）与代价导数（`L_x`, `L_u`, `L_xx`, `L_ux`, `L_uu`，可选 `F_xx`, `F_ux`, `F_uu`）；随后 `_backward_pass` 从终端 `N` 倒推到 `0` 计算前馈增量 `k` 与反馈增益 `K`（使用正则参数 `_mu` 防止 `Q_uu` 非正定）；最后在回溯线搜索 `alphas = 1.1**(-np.arange(10)**2)` 下通过 `_control` 前向更新并评估 `_trajectory_cost`，按接受情况动态增减正则因子 `_mu` 与 `_delta`。
- **滚动时域控制**：`RecedingHorizonController.control` 作为 Python 生成器，每次调用 `_controller.fit` 返回前 `step_size` 步状态与控制量，并将最优控制序列左移并用随机噪声填充尾部作为下一次热启动初值。

### 项目流程

```mermaid
flowchart LR
  DEF["定义模型与代价<br/>(AutoDiff / BatchAutoDiff / FiniteDiff / QRCost)"] --> INIT["初始化求解器<br/>(iLQR(dynamics, cost, N))"]
  INIT --> FWD["_forward_rollout<br/>计算轨迹与导数"]
  FWD --> BWD["_backward_pass<br/>求解增益 k 与 K"]
  BWD --> LS["回溯线搜索 _control<br/>评估新轨迹代价"]
  LS -->|"接受更新"| REG_DEC["减小正则 _mu<br/>检查 tol 收敛"]
  LS -->|"LinAlgError / 未下降"| REG_INC["增大正则 _mu<br/>重试或达上限退出"]
  REG_DEC -->|"未收敛"| FWD
  REG_DEC -->|"收敛"| MPC["可选: RecedingHorizonController<br/>滚动时域输出控制流"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Caller as "调用方 / 示例脚本"
  participant RHC as "RecedingHorizonController"
  participant Solver as "iLQR (ilqr/controller.py)"
  participant Dyn as "Dynamics (autodiff / finitediff)"
  participant Cost as "Cost (QRCost / AutoDiffCost)"
  Caller->>Dyn: "构建动力学 (如 CartpoleDynamics)"
  Caller->>Cost: "构建代价函数 (如 QRCost)"
  Caller->>Solver: "iLQR(dynamics, cost, N)"
  opt "使用滚动时域 MPC"
    Caller->>RHC: "control(us_init, step_size)"
    RHC->>Solver: "fit(x, us_init, n_iterations)"
  end
  loop "迭代直至收敛或达 n_iterations"
    Solver->>Dyn: "f, f_x, f_u (可选 f_xx/f_ux/f_uu)"
    Solver->>Cost: "l, l_x, l_u, l_xx, l_ux, l_uu"
    Solver->>Solver: "_backward_pass 计算 k[i], K[i]"
    loop "回溯线搜索 alpha"
      Solver->>Dyn: "_control 前向推演 xs_new, us_new"
      Solver->>Cost: "_trajectory_cost 评估 J_new"
    end
  end
  Solver-->>Caller: "返回最优轨迹 (xs, us)"
```

*图依据：基于 `ilqr/controller.py`、`ilqr/dynamics.py`、`ilqr/cost.py`、`ilqr/autodiff.py` 及 `ilqr/examples/cartpole.py` 源码整理。*

## 工程实践

- **后端选型**：`README.rst` 与源码注释指出，`AutoDiffDynamics` 启动编译较慢但求导精确；`BatchAutoDiffDynamics` 通过批量梯度显著加快编译与单步求导（但不支持二阶 Hessian）；若仅要求快速原型且无需 Hessian，`FiniteDiffDynamics` 可即时构造但需调节 `x_eps` / `u_eps` 避免数值不稳定。
- **依赖版本与历史栈**：`setup.py` 声明依赖 `numpy>=1.16.3`、`scipy>=1.2.1`、`six>=1.12.0` 与已停止维护的 `Theano>=1.0.4`（兼容 Python 2/3），在现代 Python 环境中安装 Theano 需额外关注编译器与 NumPy 兼容性。
- **控制约束与角度处理**：内置示例（`CartpoleDynamics`、`InvertedPendulumDynamics`）用 `[sin(theta), cos(theta)]` 增广角度状态以避免周期跳变，并用 `tensor_constrain` 将控制力矩/力通过 `tanh` 限制在 `[min_bounds, max_bounds]` 内。

## 局限

- 本页是对提交 `dd3a29db` 的静态源码与文档核对，未执行 `setup.py` 安装、`examples/*.ipynb` 运行或求解精度基准测试。
- 项目核心自动微分依赖较早期的 `Theano>=1.0.4`，且使用 Euler 离散积分，步长 `dt` 过大可能导致仿真与优化发散。
- 仓库 `LICENSE` 与 `setup.py` `license` 字段标注为 GPL-3.0，而 `setup.py` classifiers 中列有 MIT License，商业或衍生集成前需自行核清许可兼容性。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/anassinator/ilqr)
- [核对的 README](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/README.rst)
- [核心控制器 controller.py](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/ilqr/controller.py)
- [动力学模块 dynamics.py](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/ilqr/dynamics.py)
- [代价模块 cost.py](https://github.com/anassinator/ilqr/blob/dd3a29dbb5f505d8c2168a35caa0ee7f39a6e5a9/ilqr/cost.py)
- [档案与版本信息](../../sources/repos/repo-anassinator-ilqr.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
