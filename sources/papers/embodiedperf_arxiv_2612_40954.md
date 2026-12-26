# EmbodiedPerf：From Policies to Systems

- **类型：** paper
- **原文：** https://arxiv.org/abs/2612.40954
- **全文：** https://arxiv.org/html/2612.40954v1
- **版本：** v1，2026-12-24
- **机构：** 哥伦比亚大学、佐治亚理工学院、哈佛大学
- **作者：** Yichong Zhang、Jiayi Qian、Yanxiang Zhu、Zizhuo Wang、Jason Jabbour、Zishen Wan
- **项目：** https://wan-research-group.github.io/EmbodiedPerf/
- **代码：** https://github.com/wan-research-group/EmbodiedPerf
- **核对范围：** v1 HTML 正文 §§1–10、公式、全部 20 个 figure 与 20 个 table 元素（含子图/子表）、74 条参考文献目录（计数）与致谢；无独立附录。阅读图注、表格及技术内容，未逐像素审核图片或阅读各被引论文。项目站完整正文和实际代码另见归档。
- **通读：** 已完成
- **入库日期：** 2026-12-26
- **映射：** [EmbodiedPerf](../../wiki/entities/paper-embodiedperf.md)

## 测量协议与结论

- 单元是 task-policy-runtime-hardware；sim wall-clock / sim-for-real replay / physical robot 三种模式分开。请求 latency=dispatch 到输出可用；周期 response=scheduled release 到输出可用；任务 latency 仅活跃 episode，不含初始化预热 reset；能量相同窗口及 scope（H100 GPU、Thor board、Orin module）。
- 成功率所有尝试；任务时间/能量成功 episode 平均，若计入失败重试应另报 total energy / successes。十次 RoboTwin 示例 π0.5 5.57→27.94 kJ/成功（含失败），DM0.5 7.27→7.27 kJ，排序反转，不与 Table 3 100 次样本混算。
- 50 Hz 逐拍顺序实现，超过一期未 dispatch 则 skip；completed-only P50/P99 与 scheduled, completed, skipped 分开。控制 5000 releases，1 kHz native C sampling（996–1000 Hz、无 dropped records），低频 20Hz（中位 19.94Hz）；采样开销控制 response 中位 1.6%、低频 timing 最多 2.2 ms。
- H100 Table 3 RoboTwin TurboVLA/DM0.5 29.7/784.3ms 单次、191/4.3 calls、60.74/62.13s、88/95% success；不以 26× 推理速度冒充任务速度。8 配置中 5 个动作时间超过 90%，纯 inference wait 消除上限 1.02–1.10×。Loaded idle 81–95% H100 GPU 能量等效基线、batch1 kernel 13–28% request time；不是所有任务功耗。
- 模型：operator roofline δ+max(F/Π,B/W)；DAG critical path；L=L0+nLstep；Wi=max(0,di+Li−e(i−1))、ei=e(i−1)+Wi+τi；energy=sum P(s)Δt；response=release-to-dispatch+service，后者再分自身计算和等待。已知实际 calls/actions/outcome、单独校准 latency/power，四类优化 task-time 最大误差 11.21%、energy 3.1%，并非未知任务预测成功。
- Table 6 Fast-WAM Thor 执行 horizon 10→32 动作/次，task10.578→7.234s，49/50→47/50；提前 2 动作 dispatch 12.164s、40/50：过旧观测与动作数增加会抵消 overlap，不能只算局部延迟。Thor 固定 GPU clock cap 降 board energy，Orin 反而增加 module energy。
- Policy Backbone：MPS common execution domain + prioritized control stream，依赖就绪时优先，非强制 GPU 任意 kernel 抢占/硬实时保证；adapter graph/buffers → compiler 拓扑排序/仅输入输出 host copy → native 一次 enqueue，最终 completion event。原 backend PyTorch 与 ONNX Runtime 不变。
- Table 7 Thor OpenHLM+SONIC 50Hz P99 21.949→4.371 ms（约5.02×），单独 6.693ms；默认 DVFS 中位 5.009 /2.791 /1.820ms；仿真 replay 三组落地 44/50、28/50、47/50，300 N 扰动；不是真机落地成功。最高5.8×系另一对 Ψ0+SONIC decoder；H100 最高3.0×，Orin 最高2.8×。
- Table 8 每100s Orin OpenHLM+full SONIC：control 4994→5000/5000，high-level 64→68/120。68/120 是 completed 而非 on-time，更非低频 1.2Hz 保证。GPU stream priority ≠ 硬实时；持续 deadline miss 需按完整 slot 报告。
- 真机独立示例：RTX5090 host + Franka π0.5 取绿色方块，P50 request 63.69ms、策略1.821Hz、动作14.59Hz；目标10cm、执行9.86cm/3.187s，非完整部署成功率或 Policy Backbone 真机验证。RUA replay 仅一成功轨迹一配置，cloud 只计 client 端能耗。

## 证据边界

项目可访问 MIT SDK、集成补丁、Policy Backbone core；具体模型权重、backend adapter（如实际 CUDA graph 绑定）由上游自行提供。原文作者报告，未复跑真实策略或 GPU。详见[代码核查](../repos/embodiedperf.md)与[项目站](../sites/embodiedperf.md)。
