# freedof CableSim 官方源码与技术文档

- **仓库：** https://github.com/freedof/CableSim
- **固定提交：** [fa9f50761e0e9dd7974e4374354a048071f9c251](https://github.com/freedof/CableSim/tree/fa9f50761e0e9dd7974e4374354a048071f9c251)（2027-01-02 核查）
- **署名：** NOTICE 为 freedof，无可靠公开个人作者署名，不推测姓名或单位。
- **许可：** [Apache-2.0](https://github.com/freedof/CableSim/blob/fa9f50761e0e9dd7974e4374354a048071f9c251/LICENSE)，第三方依赖/分发资产遵循自身许可，见 docs/dependencies.md 与 THIRD_PARTY_NOTICES.txt。
- **核对范围：** README、element-selection-guide.md、testing.md、solver-verification-roadmap.md、完整《拖曳缆IMEX求解器推导》及附录 A、examples/README.md、MoorDyn 对照说明；核读 architecture.md 工作台、单元、积分、事件与边界章节及 C++ 入口、核心 step / IMEX、轴向力曲线实现和原始测试。未逐文件审阅所有前后端业务、所有算例源码与资产；未运行整套 CTest 或工作台。
- **通读：** 已完成

## 证据与边界

- 四种基础几何：centerline-lumped、der-axial、der-axial-bending、quadratic-rod。拉压双线性是本构变体，集中/一致质量是质量离散，IMEX/半隐式欧拉是积分器，不能混作单元种类。DerFull、CosseratRod、截面扭转、XPBD/可微路径是预留或未来方案。
- 轴向 IMEX 主路径按轴向刚性装配 3×3 块三对角、求解位移；水阻等外载与弯曲主要在显式项，接触按当前实现另有积分后约束修正。推导文档是早期模型设计，不把其中简化接触与未来展望当全部当前实现。规定平台位姿到导缆口运动属于单向边界输入，不含船体动力反馈。
- 官方入门定长 10m 竖缆：相同采样 0.01s，横流 1ms 与 0.5ms 最大首段张力 19.8288/20.0947 N，最终 11.9627/11.9628 N；静水直接 17.5602→10.0519 N（最大/末帧），静水平衡 9.75 N 保持。10 N 支点反力 vs 首段中点 9.75 N 非同一读数。
- [MoorDyn-C 2.7.2 对照](https://github.com/freedof/CableSim/blob/fa9f50761e0e9dd7974e4374354a048071f9c251/tools/f14_moordyn/README.md)：定长矩阵 53/54 通过，静力初始化 6/6，另动态主矩阵 18 组有 3 组触底峰值超作者筛查阈值。3m 定长缆 24 段、0.03125 ms，前 250 ms 两程序各自的逐步峰值 0.630255/0.630727 N；同 dt 从 12段到24段 CableSim 0.885447→0.630255 N（−28.82%）。数值相互接近不代表网格收敛或实测真实，非物理误差认证。
- 收放拓扑与抗弯、接触的组合限制：开阔水域抗弯收放有案例，固定长度和部分轴向贴床有案例；同时大规模贴床滑动、抗弯及动态网格未全面验证。二次杆正式湿缆入口限固定缆口、定长静水无海床，专项验证不是任意工况。纯拉松缆不保证保长。
- 本机验证：原始 `work/dynamics_solver_cpp/tests/axial_force_curve.cpp` 直接以 g++ C++17 编译（无 CMake，按源码依赖链接），输出 PASS axial curve: response, work, derivatives, linear limit and invalid data；四组检查分别覆盖分段力/能量/导数、DER 装配、线性极限、非法输入。未运行完整湿缆、MoorDyn 或真机水池试验；上述数值均为作者资料，不冒称复现。

## 对应节点

- [CableSim](../../wiki/entities/freedof-cablesim.md)
