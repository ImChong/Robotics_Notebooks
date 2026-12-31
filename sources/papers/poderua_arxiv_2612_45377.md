# PodeRUA: Pointing and Coding Turn Small VLMs into Robot-Use Agents

- **类型：** 论文
- **原文：** [arXiv:2612.45377v1](https://arxiv.org/abs/2612.45377v1)（2026-12-28），[全文](https://arxiv.org/html/2612.45377v1)
- **作者：** Chongyu Fan、Gaowen Liu、Ramana Rao Kompella、Sijia Liu
- **机构：** 密歇根州立大学、思科、IBM Research
- **项目页：** [PodeRUA](https://chongyu-fan.netlify.app/posts/poderua/)
- **代码及模型：** 论文链接 GitHub OPTML-Group/PodeRUA、HF OPTML-Group/poderua；2026-12-31 复核两入口 404，HF 作者模型搜索未找到 PodeRUA。
- **核对范围：** arXiv v1 HTML §1–7、Tables 1–7、Figures 1–9、影响声明、Appendix A–D（坐标变换、正常/恢复样例、代码引擎示意、真机设置）。原文可用；公开 harness、训练数据与权重尚不可取，未执行模型。
- **通读：** 已完成

## 核心信息

- 每轮生成 Python 单元，解析目标像素与 3D 偏移交给确定性 depth/deproject/IK 接口。持久变量与夹爪状态支撑跨轮记忆、失败恢复。训练端每个任务簇由代码引擎读取仿真特权状态并写模板，仅保留成功 rollout。恢复轨迹首个抓取执行时人为偏移 3.5–5.5 cm，扰动轮仍在上下文但不计 SFT loss。
- §5/Table 4：RTX A6000 单 GPU vLLM 逐轮回放 greedy，16-bit 1.17 s；缩词表 0.96 s；加 8-bit 0.66 s；CPU 模板+n-gram speculative draft 0.22 s，LIBERO-PRO 58.5/58.6/58.4/58.3%。模型保留与 greedy 一致的 draft 前缀；0.6 s 是成功回合模型累计时间而非物理控制总时长。
- §6：RynnBrain1.1-2B 各 benchmark 独立 LoRA，r64/α128、20 epochs、batch32、3e-4、5% warmup；LIBERO 90.2%、LIBERO-PRO 四套 58.7%、不含 Long 68.4%、RoboDojo 30.08% SR/35.81 Score；Franka 三任务各30次，93.3/96.7/63.3%，平均84.4%。真实训练另用遥操作演示及新 LoRA（500 steps，batch32），非纯仿真零样本。Appendix D：双 ZED 2i 深度通过 GPU SGBM，腕相机只有 RGB；20Hz 笛卡尔目标、8cm/s 限速与固定工作空间，停滞或剩余误差超过2cm停止；没有广泛安全验证。

## 对 wiki 的映射
- [PodeRUA](../../wiki/entities/paper-poderua.md)
