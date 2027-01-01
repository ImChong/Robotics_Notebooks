# kudacc: A Vendor-Independent, Retargetable CUDA Compiler for Heterogeneous Edge Targets

- **作者：** Misa Zhu、Tony Tseng、Damon Yu；EwokOS Project。
- **第一手原文：** [官方 20 页英文 PDF](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/papers/kudacc_paper_en.pdf)；[中文 PDF](https://github.com/MisaZhu/ewokos/blob/d6eb1972a93a30e1ed56cab7f4f2d7e631404c26/docs/papers/kudacc_paper_zh.pdf)。
- **源码：** [EwokOS 项目子模块](https://github.com/MisaZhu/ewokos.projects/tree/f3be0da150606eb400e0b6c189f9aec608e08131/kudacc)。官方 PDF 结论声明 kudacc MIT；主仓不同许可。
- **核查日期：** 2027-01-01。公开仓内技术论文，未核实会议发表/同行评审。
- **核读范围：** 英文 PDF 20 页，§1–13、图表文字及附录 A–C；未审查每张图的视觉布局，未逐篇通读其参考文献；中文是同一工作另一语种，不声称重新完整核读。
- **通读：** 已完成

## 主要贡献与边界

1. 以宿主预处理、kfe 前端、GPU GLSL ES 3.10+kmeta / RV64 RVV C99+rvmeta、目标后端、kfatbin 五阶段实现有限 CUDA C 子集编译。后端只解释中间表示，不再次解析 CUDA。参数窗口 0x160；指针 8B、标量 4B，独立 sidecar 记录参数、workgroup、shared bytes、null-mask 等。编译器在主机端，设备运行时 KUDA 只加载选择目标并派发。
2. §5.9 规定 GPU C01–C15 / RV R01–R12 合约，检查二进制布局、记录与代码一致；只在输入符合子集和后端履约时论证观察量保留，不是对所有 ISA 和 floating-point 行为的形式证明。作者用一规则一反例、8 次截断与 2,000 单字节变异分别验证两个 checker；实际两个 sidecar 58/60 项均 conforming。
3. §6–8 主要评估四类目标：GA10B、Adreno 690、V3D 7.1、RV64 RVV/K3。较早算子集合 38 个源合成 33 kernel，每目标无 translation unit failure；当前 NV 81 个 kernel 且 1 个被拒（68,608B 静态共享内存超 48KiB），Pi5 39/58 侧记录；V3D 不支持超过4 SSBO、静态共享、shuffle、超过256 threads。在当时论文中 Adreno kudacc 结构验证通过，真板 native 路径仍为手写 pipeline；不要据此声称 kudacc 编译的 Adreno 模型已完成数值对比。GA10B 与 nvcc 真板逐位一致，Pi5 504 PASS/0 FAIL，RV 57 个附加 CUDA kernel 在 QEMU VLEN 1024/256 加 K3 真板检查；均为作者报告的分层验证。
4. §10–11 主动拒绝 unsupported（如 WMMA、double、dynamic parallelism、完整模板、PTX 输出和 host link），历史 GLSL 路径的窄化需区分数值域；后续设计要求能力申报与独立 expected-kernel 集。§12 计算图 capture/instantiate/replay 关注 launch overhead，非 arithmetic 加速；仅 kernel/empty nodes，不宣称 CUDA Graph 全接口支持。关于图生命周期，更新的官方 wiki 32 明示销毁图后 exec stale，而技术论文较旧描述有出入，实际以固定运行时代码/测试为准，不据此保证对象销毁语义。
5. §8.7 Table 3 明确不宣称固定模型跨四目标实测性能，附录 C artifact evaluation package 待补，§8.8 冻结环境/独立复现待完成；后续 README/板卡 benchmark 是独立的更新证据（见[仓库归档](../repos/ewokos.md)），不能反推原论文完成该矩阵。
6. 附录 A 给出 make test/check-ops/check-passes/check-rv 和目标产物命令，附录 B 给出一算子到 GLSL/sidecar 的示意；本次未运行这些编译测试（子模块、交叉工具链与真板未准备）。

- **映射：** [EwokOS](../../wiki/entities/project-ewokos.md)
