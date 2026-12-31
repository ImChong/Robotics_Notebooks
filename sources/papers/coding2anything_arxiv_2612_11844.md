# Coding2Anything: Code as an Interface for Generation

- **类型：** 结构化叙事综述（arXiv 预印本）
- **原文：** [arXiv:2612.11844v3](https://arxiv.org/abs/2612.11844v3) · [PDF](https://arxiv.org/pdf/2612.11844v3)
- **版本：** v1 2026-12-06、v2 2026-12-10、v3 2026-12-22。
- **作者：** Ke Wang, Jingtong Tan, Chengyu Shen, Zhen Hao Wong, Runming He, Haoyuan Liang, Xi Chen, Dave Christian Thio, Yunpu Xu, Guowen Li, Qiuyan Sun, Zhen Huang, Yizhi Gao, Yukang Huo, Fanyu Lin, Xinyu Liu, Bohan Zeng, Zhou Liu, Hongcheng Gao, Shipeng Luo, Gangtao Xin, Chong Chen, Zhenyu Liu, Wentao Zhang.
- **机构：** 清华大学、中国人民大学、北京大学、复旦大学、电子科技大学、北京中关村学院、中国科学院自动化研究所。
- **官方仓库：** [OpenDCAI/Coding2Anything](https://github.com/OpenDCAI/Coding2Anything)，[配套资料核查](../repos/coding2anything.md)
- **核对范围：** v3 PDF 74 页，正文第 1–60 页含 §1–7、图、表、公式与方法/评测/局限，文末参考文献第 61–74 页（256 条）；2026-12-31 核读。引用研究的数字按综述记述，不表示逐篇再核读或独立复现。
- **通读：** 已完成

## 核心摘录（归纳）

1. §2、图 2–5：程序是模型和领域执行器的接口；可直接交付源码/证明，也可作为中间场景规范，或编排已有 API/技能。执行器接收初始状态、权限和程序，产生结果、实际新状态和反馈。只有存在执行语义且后续任务依赖运行结果，才属于综述核心；纯 GUI 操作或单次序列化关节目标是邻近范式。
2. §3：七个可组合机制为任务理解/规划、程序表示、候选生成与搜索、执行框架、核验与修订、学习、记忆复用。不是固定七步算法。搜索反馈与独立验收分开，更新模型权重与保存经验/技能库分开；保留前序约束、检查副作用、避免无条件重试。
3. §4：五类评测为程序正确性、产物质量、交互成功、编辑一致性、长任务完成；分母须包含所有尝试，不能只比较成功结果质量。候选池 oracle 覆盖与最终选中率不同。三种计数口径不得混同：图 1 选取 92 项（39 系统/方法、53 基准），基准登记 129 项，表 1 对照 32 篇综述。登记按七域为 27/14/18/19/15/22/14。
4. §4.3.6、§5.6：机器人/仿真分为可编程环境、世界状态转移及技能记忆、任务/示范/奖励生成、代码策略及在线 Agent；真正的状态变化与物理测量必须独立核验。PyRUA-Lean 在 700 个仿真实例中比较同规划器、原语与调用预算，综述引用成功率 63.1%→71.7%，共同成功案例调用 17.0→8.7；不能据此宣称所有任务或所有机器人都获益。
5. §5.7、§6：科学工作流中，求解代码跑通与物理正确分离（ChatCFD 315 个案例，成功运行 82.1%，物理保真 68.12%，均为引用研究）；设备校准、主管确认和独立实测仍重要。图 13–14 提出可靠性、持续性、迁移、价值四个评价问题，建议固定目标任务、工具和预算对比迁移；有限二进制表示能否完整刻画物理世界仍是开放猜想。

## 对 wiki 的映射

- [Coding2Anything 综述](../../wiki/entities/paper-coding2anything.md)
