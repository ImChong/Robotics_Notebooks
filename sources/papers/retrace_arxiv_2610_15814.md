# ReTrace: Cross-Stage Failure Attribution for Self-Improving Robotic Manipulation

- **arXiv：** [2610.15814v3](https://arxiv.org/abs/2610.15814v3)（[HTML](https://arxiv.org/html/2610.15814v3) · [PDF](https://arxiv.org/pdf/2610.15814v3)）
- **DOI：** `https://doi.org/10.48550/arXiv.2610.15814`
- **版本与日期：** v1（2026-10-11）、v2（2026-12-03）、v3（2026-12-07）
- **作者：** Yue Yu, Bin Zhu, Junhui Li, Jiayu Wang, Shijie Zhou, Jingjing Chen
- **机构：** 复旦大学（College of Computer Science and Artificial Intelligence / Institute of Trustworthy Embodied AI, Fudan University）、新加坡管理大学（Singapore Management University）
- **项目页 / 源码：** 截至 2026-12-31，arXiv 摘要、HTML 全文与公开检索均未列出 ReTrace 官方项目页或源码仓库（注：部分作者 Lab 关联其他仓库 `Qwen-Applications/skill-self-play`，但并非本文官方实现）。
- **入库日期：** 2026-12-31
- **核对范围：** 通读 arXiv:2610.15814v3 HTML 全文（Abstract、§1–5、Table 1–4、Fig. 1–10 图注、Eq. 1、Appendix A 控制/相机/成败判据、Appendix B OOD 泛化、Appendix C 执行可视化）。
- **通读：** 已完成
- **一句话说明：** 针对跨阶段依赖操作任务（局部动作成功却导致下游失败），提出无示范、无参数更新的双智能体回溯归因与渐进修正框架，将已验证修正沉淀为可复用操作技能。

## 核心问题与机制

1. **跨阶段依赖（Cross-Stage Dependencies）：** 早期决策（如抓取位置/姿态）可能完成局部目标，却在后续阶段（抬升、旋转、插入）引发力矩失衡或碰撞风险；局部即时重规划与通用反思难以解决归因与延迟反馈评估难题。
2. **双智能体 + 演进经验记忆（§3.1）：**
   - **Executor：** 回合内闭环规划，按观测 $o_t=(V_t,s_t)$ 与经验记忆输出动作块（action chunk）。
   - **Attributor：** 回合结束后对比当前轨迹 $\tau_r$ 与上一轨迹 $\tau_{r-1}$，回溯定位上游根因并提出修正。
   - **Experience Memory：** 区分已验证技能 $\mathcal{S}$、容量受限的待测修正缓冲 $\mathcal{B}$（$|\mathcal{B}| \le K$，控制单次变动因子数）与执行历史。
3. **归因驱动渐进改进（§3.2）：**
   - 每条待测修正形式化为 $\delta_i^{(r+1)} = (p_i, c_i, \rho_i^{(r+1)})$（问题 $p_i$、调整方向 $c_i$、规划幅度 $\rho_i^{(r+1)}$）。
   - 跨回合对比对应阶段变化（而非仅看任务最终成败），将修正判为 `effective`、`ineffective` 或 `uncertain`。有效但未完全解决者保留在 $\mathcal{B}$ 中固定 $(p_i,c_i)$ 并调整幅度 $\rho_i$；有效做法与确认无效的教训写入 $\mathcal{S}$。

## 关键实验结果（Franka Research 3 真机）

- **控制接口（Appendix A.1）：** 7 维动作（基座系 6D 末端 delta 位姿 + 1D 夹爪），标称 10 Hz，平移缩放 0.05 m、旋转缩放 0.2 rad。探索期固定 10 步/决策（~1 s）；推理评测期模型自选 10/20/30 步/决策。
- **相机与预算（Appendix A.2 / §4.1）：** 共用 3 相机（侧视、前视、腕部），插头插入额外增加 1 路插座近景相机（共 4 路）；决策预算 25 步（插头插入 35 步）。
- **Table 1（主结果，各 10 次试跑，由 GPT-6 Astra-high 学得技能）：**
  - **GPT-6 Astra-high 基线（无技能）：** 香蕉 100%、堆方块 90%（均值 95%）；倒球 20%、插头 10%（均值 15%）。
  - **GPT-6 Astra-low：** 香蕉 100%→100%、堆方块 80%→100%；倒球 0%→100%、插头 0%→80%（跨阶段均值 0%→90%）。
  - **GPT-6.1 Sol-high：** 香蕉 90%→100%、堆方块 70%→100%；倒球 10%→70%、插头 0%→90%（跨阶段均值 5%→80%）。
  - **GPT-6.1 Sol-low：** 香蕉 100%→100%、堆方块 60%→100%；倒球 30%→80%、插头 0%→60%（跨阶段均值 15%→70%）。
- **Table 2（跨回合学习效率，10 次独立探索，上限 5 回合，Astra-high）：**
  - Harness VLA：@1 0% / 0%（均 0%）、@3 50% / 30%（均 40%）、@5 60% / 50%（均 55%）。
  - ReTrace：@1 20% / 0%（均 10%）、@3 90% / 50%（均 70%）、@5 90% / 90%（均 90%）。
- **Table 3（消融，Astra-high 均值 @3 / @5）：** `+ two agent` 40% / 55% → `+ Failure Attribution` 60% / 65% → `+ Progressive Improvement`（完整 ReTrace）70% / 90%。
- **Table 4（OOD 场景泛化，标准场景所学技能迁移至换位姿+干扰物场景，10 次试跑）：**
  - Astra-low：倒球 20%→80%、插头 0%→60%（均 10%→70%）。
  - Sol-high：倒球 20%→60%、插头 0%→50%（均 10%→55%）。
  - Sol-low：倒球 0%→70%、插头 0%→30%（均 0%→50%）。
- **决策次数（§4.5）：** 12 组评测配置中 11 组平均决策调用数下降（例如香蕉抓取 Sol-low 从 18.4 降至 14.8）。
- **具体学习轨迹（§4.4，Fig. 6）：**
  - **倒球：** Attempt 1 握勺柄末端导致力矩失衡滚落 → 回溯提议向勺头方向移动抓取点 → Attempt 2 成功。
  - **插头插入：** Attempt 1 抓姿导致旋转后腕部相机低于插头插脚引发碰撞风险 → 提议抓取前夹爪倾斜 0.5 rad → Attempt 2 改善但未完全避险 → 保留该修正并将幅度增至 0.9 rad → Attempt 3 成功。

## 局限与核实备注

- 官方未开源代码、提示词模板、待测缓冲容量 $K$ 的具体取值及原始轨迹日志，难以直接复现实验细节。
- 仅在 1 台 FR3、4 个桌面任务（每配置 10 次）评测，且探索期每次从固定初始状态复位；未报告端到端墙钟耗时与 API token 成本。
- 插头插入依赖额外的插座近景相机；零样本基线强依赖闭源前沿模型（GPT-6 Astra / 6.1 Sol）。
- **二手报道差异：** 2026-12-31 RobotsHub 微信公众号文章将插头插入失败概括为「第一下抓得太靠前，夹爪堵住了插口」；论文 v3 §4.4 实际记录为「旋转后腕部相机低于插头插脚造成碰撞风险」，以论文原文为准。

## 对 wiki 的映射

- [ReTrace 实体页](../../wiki/entities/paper-retrace-failure-attribution.md)
- [Harness VLA 实体页](../../wiki/entities/paper-harness-vla.md)（Table 2 直接对比基线）
- [智能体操作策略](../../wiki/methods/agentic-manipulation-policies.md)
