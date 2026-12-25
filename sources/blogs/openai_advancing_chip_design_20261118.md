# Advancing chip design with OpenAI models

- **类型：** 作者原始资料
- **链接：** <https://openai.com/index/advancing-chip-design-with-our-models/>
- **发布：** 2026-11-18，OpenAI
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** 官方正文五节、四张交互式 Vega-Lite 图的网页内嵌数据（58/66/55/54个分组点，n总和9881），生产案例、合作、eval定义及作者局限；未获取原始 RTL/netlist 或测试轨迹。

## 关键事实与边界

- 早期 GPT-o3 mini 帮助 Jalapeño 浮点运算、转换、归约、流水线逻辑重写；向量单元标准单元面积估计下降13%，矩阵单元10%；一处 multiplier cell area约−15%、2→1周期，adder约−15%、仍2周期；文章称硅验证。
- AMD flagship GPU IP 在优化基线上 PPA up to14%，约5个月内完成其估计一年进展；部分改动进入送制造设计，CPU 为各块个位数 PPA 增益。14%是相对 PPA 的最高作者报告，不是全 GPU 综合吞吐。
- 基准 PicoRV32 与 Ibex 32-bit RISC-V，两个任务为既有 SystemVerilog RTL 优化与从规格/接口模板写设计。仿真检查失败或面积>原核16×即0；其余以隐藏workload几何平均 IPC × Yosys 估计最大频率（指令/s）计分，各核最佳观察 throughput =1，包含失败零分的均值。无真实流片时钟验证。
- 四图合计 58+66+55+54=233个分组点，n求和9881。共同图横坐标约108195（正文约112k tokens），GPT-6.2 Astra/6 Astra 的 PicoRV32 RTL 0.6431/0.3172；Ibex RTL 0.4662/0.2790；从规格 PicoRV32 0.7267/0.4096、Ibex0.7564/0.3634。分别 n118/45、111/59、103/45、98/52；非成功率，图中是 mean normalized throughput。
- 从规格可省掉未要求的性能计数器/额外指令等；更紧 area cap、完整功能、物理综合时序更符合生产设计。合作训练 GPT-Synopsys 是文章所述后续合作，未找到本研究可复现代码。

## 知识节点

- [对应独立详情](../../wiki/entities/article-openai-chip-design-rtl.md)
