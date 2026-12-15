# 优化软件一手指南与接口对照

- **核对范围：** 2026-12-15。比较文档所列求解输入、求解器/建模角色和连接接口。没有执行跨工具速度测试。
- **通读：** 已完成
- **QP：** [qpOASES 官方 README 的算法与热启动段](https://github.com/coin-or/qpOASES)；[OSQP 仓库档](../repos/osqp.md)；[HPIPM 作者论文](../papers/hpipm_arxiv_2003_02547.md)。
- **NLP：** [CasADi 文档 §§1.1、3.9、4.5–4.6、5](https://web.casadi.org/docs/)；[Ipopt 官方文档 Overview 和 Mathematical Background](https://coin-or.github.io/Ipopt/)。前者表述问题、导数和插件入口，后者执行连续非线性优化。
- **锥规划：** [CVXPY 入门与状态定义](https://www.cvxpy.org/tutorial/intro/index.html)；[Clarabel 支持的锥和接口](https://clarabel.org/stable/)；[MOSEK 优化器 Python 手册 §6.3](https://docs.mosek.com/latest/pythonapi/tutorial-cqo-shared.html)。
- **控制与规划：** [acados](../repos/acados.md)、[OCS2](../repos/ocs2.md)、[Crocoddyl 论文和代码](../papers/crocoddyl_icra2020_and_repo_reading.md)、[Drake 官方资料](drake_official_overview.md)、[cuRobo 入口](../repos/nvlabs-curobo.md)。
- **线性子问题：** [Nocedal 和 Wright §7、§10](../courses/numerical-optimization-nocedal-wright-2006.md) 用于核对结构与分解选择。
