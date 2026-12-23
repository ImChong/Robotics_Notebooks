# Keep Moving, Robot — AsyncRUA

- **原文：** [arXiv:2612.35234v1](https://arxiv.org/html/2612.35234v1)；[PDF](https://arxiv.org/pdf/2612.35234v1)
- **作者／机构：** Shihua Zhang、Zhenxiong Tan、Shizun Wang、Qiuhong Shen、Xinchao Wang；National University of Singapore（xML Lab）
- **核对日期：** 2026-12-23
- **核对范围：** 全文 §1–5、图1–7、表1–9 与附录 A–D（控制时间预算、制动、配对计时、消融）；原文 HTML 与官方代码对读。
- **通读：** 已完成
- **项目：** https://suhzhang.github.io/AsyncRUA/
- **代码：** https://github.com/SuhZhang/AsyncRUA （MIT）
- **对应节点：** [AsyncRUA](../../wiki/entities/paper-async-rua.md)

## 关键事实

- 同一个冻结 SPAR-9B-RL-LIBERO-Fast，贪心解码 H100，基准控制 20 Hz。预测以预计状态和上一轮图片为条件；真实观测校正使用 draft 重验 token，字段偏差超过 1 cm／0.05 rad 或夹爪符号变化时发制动信号；预测与制动阶段均保留夹爪状态。若制动信号与完整更新恰落同一个控制边界，直接执行更新。
- A.2：超过 2 s 的请求仍计入逻辑耗时，但仿真不前进；若 update 超限，该轮禁用预测与 blending。时间包含首次等待和失败回合，排除渲染与通讯，不是真机时延。
- 表1/6：2,000 / 10,030 / 8,000 对试验；LIBERO 1989/2000→1986/2000，11.47→7.92 s；Plus 9042→9077，12.91→9.51 s；PRO 6228→6352，14.86→11.59 s。表9：后二者实际执行时间反而增加，空闲减少抵消。
- 表4：41,519 个同步回合离线预测位移平均误差 0.99 cm（重复上一指令 2.78 cm）；预测与更新精确 token 一致仅 5.8%，28.86% 超字段容差。实验非实机接触安全证明。

## 对 wiki 的映射

[AsyncRUA](../../wiki/entities/paper-async-rua.md)：RUA 执行调度与低延迟接口设计。
