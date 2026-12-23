# Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents

- **原文：** [arXiv:2612.35146v1](https://arxiv.org/html/2612.35146v1)；[PDF](https://arxiv.org/pdf/2612.35146v1)
- **机构：** 香港大学、南洋理工大学、北京大学、新加坡科技研究局、中山大学
- **作者：** Chubin Zhang、Zhibin Wang、He Zhu、Xingrui Yu、Yikai Zhao、Yuhan Chen、Bo An、Lingkai Kong
- **核对日期：** 2026-12-23
- **核对范围：** 全文 §1–6、图1–10、表1–13，附录 A–F（提示词、训练数据生成、GPU 成本、仿真/真机评测、接口变化与误差恢复消融、留出技能实验）。
- **通读：** 已完成
- **项目：** https://bennidict23.github.io/Datum-4B/
- **代码：** https://github.com/bennidict23/Datum-4B
- **对应节点：** [Datum](../../wiki/entities/paper-datum.md)

## 关键事实

- 训练时特权物体姿态／接触由仿真脚本生成带计算过程的 reasoning 和 JSON 动作；部署只看双视角 RGB、末端反馈、指令和控制说明，不读物体真值。改变坐标原点、轴、单位、字段名和绝对／相对表达时保持实际运动不变、同步转换观测/指令/标签。注入失败后仅保留后续脚本能完成任务的修正。
- 2,543 布局，69,177 条不同机器人观察—动作；抽样 98,832 训练记录占 70%，另 42,357 通用自生成问答占 30%。LoRA r64、13,383 步、8 A800。37.5 H100 等效 GPU 小时 SFT 含回放生成；CPU 415 核小时另计。40 次 GRPO 后累计 130.1 等效小时；PEAR 33,000 是按更新比例估算，非同硬件实测。
- LIBERO 标准 2,000 次：1485/2000→1612/2000，PEAR 74.4%（SFT 74.25%，按论文取 74.3%）；主 RL 从标准评测起点采样，不是严格未见起点。独立留出 800 起点从 595→642 成功（20 次更新）。未给旋钮示范的组在转旋钮 20 次均失败，不能据此宣称奖励可学所有新技能。
- 真机单臂由仿真 Franka 转移，固定相机校准及命令坐标适配，抓放 15/20（SFT 与 RL），无颜色提示匹配 2/10→4/10。未验证长时程通用操作。
- 附录 E：夹爪反号规则可达 94/100（SFT），而阈值 ±5 规则 0/100；给示例后 91/100。能读懂规则不意味着能稳定执行。附录 C：20.7 GiB BF16 峰值（32 并行环境），不能推断 RTX3070 8GB 能直接运行。

## 对 wiki 的映射

[Datum](../../wiki/entities/paper-datum.md)：合成示范与原生 RUA 后训练。
