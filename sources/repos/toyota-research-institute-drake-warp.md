# DrakeWarp

- **类型：** 官方源码。
- **发布方：** 丰田研究院（Toyota Research Institute），项目元数据列作者 Joseph Masterjohn、Vince Kurtz、Rick Poyner。
- **正式入口：** [官方仓库](https://github.com/ToyotaResearchInstitute/drake-warp)。
- **核对版本：** [eb027acf522a3aed9fd5cf6eabe585b26740f369](https://github.com/ToyotaResearchInstitute/drake-warp/tree/eb027acf522a3aed9fd5cf6eabe585b26740f369)，初始提交时间 2026-12-08 00:58 −05:00（北京时间 13:58）。
- **许可：** Apache-2.0；具体复用代码边界查阅固定提交的 LICENSE、NOTICE 和 third_party/licenses。
- **证据范围：** 已核对 README、依赖和许可证、示例入口、核心 step、约束与求解循环、诊断与相关测试。本次只静态核对，不声明测试实际通过或有可比较的加速收益。
- **通读：** 已完成

| 核对位置 | 可以确认什么 |
| --- | --- |
| [README](https://github.com/ToyotaResearchInstitute/drake-warp/blob/eb027acf522a3aed9fd5cf6eabe585b26740f369/README.md) / [pyproject](https://github.com/ToyotaResearchInstitute/drake-warp/blob/eb027acf522a3aed9fd5cf6eabe585b26740f369/pyproject.toml) | 首发树没有正式 release；Python 3.11–3.13、Warp 1.19 版本段、固定 Newton 1.9.0rc1；CUDA 可选。 |
| [示例](https://github.com/ToyotaResearchInstitute/drake-warp/tree/eb027acf522a3aed9fd5cf6eabe585b26740f369/examples) | 源码含落球入门、散落物、闭链 Stewart、Franka FR3 螺母与螺栓等案例；螺纹案例首次运行需下载资源。 |
| [SolverDrake.step](https://github.com/ToyotaResearchInstitute/drake-warp/blob/eb027acf522a3aed9fd5cf6eabe585b26740f369/drake_warp/solver.py#L508) / [求解循环](https://github.com/ToyotaResearchInstitute/drake-warp/blob/eb027acf522a3aed9fd5cf6eabe585b26740f369/drake_warp/solve/loop.py#L208) | 输入状态下的碰撞、刚体动力学、约束装配、热启动凸求解、积分及输出诊断。显式拒绝梯度状态。 |
