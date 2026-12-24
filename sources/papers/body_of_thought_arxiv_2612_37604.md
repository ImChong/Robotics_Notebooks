# Body-of-Thought: Benchmarking Agentic Programming with Whole-body Physical Reasoning

- **论文：** <https://arxiv.org/abs/2612.37604>
- **全文：** <https://arxiv.org/html/2612.37604v1> · <https://arxiv.org/pdf/2612.37604v1>
- **版本：** v1，2026-12-22，6 页，CC BY 4.0
- **作者：** Bowen Li、Ziyong Ma、Yifan Lin（共同一作）等；完整作者见论文首页
- **机构：** 卡内基梅隆大学（Carnegie Mellon University）、多伦多大学（University of Toronto）、加州大学伯克利分校（UC Berkeley）、富士通（Fujitsu）
- **项目页：** <https://jaraxxus-me.github.io/BoTBench/>
- **开放状态：** 2026-12-24 项目页仅见标题、总览图及摘要，无公开代码或数据下载入口；没有核实可运行 BoTBench/BoTSys 实现。
- **核对范围：** 通读 v1 HTML §I–VI、参考文献和致谢，并对照 6 页 PDF 图 1–7、表 I、脚注；无独立附录。浏览器打开实际项目页核对开放状态。未运行仿真、真机或代码。
- **通读：** 已完成

## 原文脉络

- §III：以 43 维动作接口定义目标导向 MDP；到达目标才首次给 +1。控制抽象从直接关节程序（A0）扩至 SONIC+IK（A1）、增加全身规划（A2）、再分别加入可编写 PPO 环境与奖励的通用 RL（A3）或固定运动跟踪训练器（A4）。白盒与黑盒仅区分是否可读环境实现，仍是受控沙箱。当前评测使用特权低维观测。
- §IV：任务可编辑的推理模块及混合技能通过统一 PD 目标接口交给只读路由器执行；感知服务固定。采用 ROS bag 记录失败，再修订仿真及任务代码；真机阶段控制策略权重固定。图 2–3 明示异步协调、停止与恢复。
- §V：8 张 H200 节点，48 小时/$20 token 预算，冻结方案评测 10 个未见初始配置；20 个领域里仅评测 8 项。图 4 是按难度合并的仿真结果，不是 20 项全部测试。图 5 的两条 Climbing 策略从 IsaacLab 零样本转 MuJoCo 全失败。图 6 是一个 BoxOnTable 例子，新增 A4 训练出的技能确实举放箱子。
- §V-C：在重箱 Obstructions 的 Unitree G1 + OptiTrack 实验，两种智能体每轮各 5 次，四轮后均达 4/5；严格技能前置条件会使中间轮回退。仿真 GPT 6.2 Sol/真机图 7 GPT 6.2 Astra 的名称按原文分别记，不擅自认定同一后端。
- §VI：没有示范数据和 VLA 评测，真机任务尚依赖特权状态，未来计划中的纯传感器及额外两项任务不是已验证结果。

## 对 wiki 的映射

- [Body-of-Thought 独立论文节点](../../wiki/entities/paper-body-of-thought.md)
- [官方项目页核查](../sites/body-of-thought.md)
