# Keep Moving, Robot — AsyncRUA

- **原文：** [arXiv:2612.35234v1](https://arxiv.org/html/2612.35234v1)；[PDF](https://arxiv.org/pdf/2612.35234v1)
- **作者／机构：** Shihua Zhang 与 Zhenxiong Tan 共同一作，Shizun Wang、Qiuhong Shen、Xinchao Wang（通讯作者）；论文署名为 National University of Singapore，官方项目页明确标注 xML Lab。
- **核对日期：** 2026-12-23
- **核对范围：** 全文 §1–5、图1–7、表1–9 与附录 A–D（控制时间预算、制动、配对计时、消融）；原文 HTML 与官方代码对读。
- **通读：** 已完成
- **项目：** https://suhzhang.github.io/AsyncRUA/
- **代码：** https://github.com/SuhZhang/AsyncRUA （MIT）
- **交叉归档：** [项目页](../sites/asyncrua-project.md) · [代码、权重与数据](../repos/asyncrua.md)
- **对应节点：** [AsyncRUA](../../wiki/entities/paper-async-rua.md)

## 关键事实

- §4.1：两种调度都用冻结的 SPAR-9B-RL-LIBERO-Fast，贪婪解码，vLLM 每引擎一张 NVIDIA H100，仿真控制 20 Hz。精度由官方 README 标明为 BF16，公开的 Fast 适配器也显式指定 `bfloat16`。
- §3 与附录 A：预测使用预计状态和最近的两路图像；实际观测校正时再次验证草稿 token。字段超容差或夹爪符号改变会发出制动信号，完整更新若在同一控制边界就绪则优先交接。提前衔接时对预测增量重定基准以保持预期终点。
- A.2：超过 2 s 的请求仍计入逻辑耗时，但仿真不前进；若 update 超限，该轮禁用预测与 blending。时间包含首次等待和失败回合，排除渲染与通讯，不是真机时延。
- 表 1、6：三组为 2,000 / 10,030 / 8,000 对同初态试验，共 20,030 对。同步与异步的全回合均值分别为 11.47→7.92 s、12.91→9.51 s、14.86→11.59 s。按未取整的均值计算，分别为 1.45×、1.36×、1.28×。表 9 中后两组的执行时间增加，空闲时间缩短抵消了该增量。
- 表 4：41,519 次同步动作衔接用于离线对比，预测位移平均误差 0.99 cm，重复上一指令为 2.78 cm。另有 42,811 个开始执行预测的异步轮次，5.80% 与更新的 token 完全一致，28.86% 超字段容差。论文仅提供仿真结果。

## 对 wiki 的映射

[AsyncRUA](../../wiki/entities/paper-async-rua.md)：RUA 执行调度与低延迟接口设计。
