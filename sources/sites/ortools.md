# OR-Tools 官方技术文档

- **地址：** https://developers.google.com/optimization/
- **代码：** https://github.com/google/or-tools
- **核对范围：** 2026-12-28 阅读官网总览、[CP-SAT](https://developers.google.com/optimization/cp/cp_solver)、[Vehicle Routing](https://developers.google.com/optimization/routing)、[MathOpt](https://developers.google.com/optimization/math_opt) 的主要技术说明；结合 v10.0-rc.1 实际源码、迁移指南及样例验证，未声称通读所有语言 API reference。
- **要点：** CP-SAT 使用整数约束，结果需区分可行、最优、不可行、模型无效、未知等状态；Routing 求解节点访问次序、车辆分配、维度累计容量与时间，指数复杂度导致有限时间可能只返回可行；MathOpt 将模型与后端分离，支持 GLOP、PDLP、CP-SAT、SCIP、HiGHS、Gurobi 等，C++/Python API，后端支持的变量/约束、许可和结果能力各异。PDLP 是一阶原始-对偶求解器，官方数学页支持非负对角二次项；GLOP 为单纯形 LP。
- **关联：** [固定版本源码归档](../repos/ortools.md) · [实体](../../wiki/entities/project-ortools.md)
