# Unitree Dex5-S Pen Spin：可微世界模型转笔

- **类型：** 官方代码仓库
- **仓库：** <https://github.com/unitreerobotics/unitree_dex5s_pen_spin>
- **机构：** 宇树科技（Unitree Robotics）
- **固定版本：** [0f39c6ab](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/0f39c6abad551d3d796b335b89b9449cfda1da9d)
- **版本与许可：** 22-DoF Dex5-S；Isaac Lab 3.0 / Newton / MuJoCo Warp，Python 3.12、CUDA 13.0；BSD-3-Clause，第三方许可另计。
- **核验日期：** 2026-12-28
- **核对范围：** README 全文、docs/RESULTS.md 全文、config.json、LICENSE、train/evaluate/play 入口及 rl/runner.py collect、fit_world_model、学习循环、policy.py、environment.py 步长以及选取的核心 Python 文件；未运行 GPU 仿真或真机，未遍历所有网格/二进制文件。
- **通读：** 已完成
- **知识节点：** [Unitree Dex5-S Pen Spin：可微世界模型转笔](../../wiki/entities/unitree-dex5s-pen-spin.md)

## 一手资料

- [README](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/0f39c6abad551d3d796b335b89b9449cfda1da9d/README.md)
- [固定代码](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/0f39c6abad551d3d796b335b89b9449cfda1da9d)
- [许可证](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/0f39c6abad551d3d796b335b89b9449cfda1da9d/LICENSE)

## 技术与实验核对

从 10 段参考动作和 27 个实测起始姿态构建跟踪任务；GPU 仿真采集状态、动作、接触、力矩和终止标签到 buffer；世界模型训练窗口 8 步、每轮 10 个 batch，预测状态差分和接触 logits，起始接触用仿真观测、后续 sigmoid 预测保持可微。前 500 iter 只拟合世界模型，随后 actor/critic 在 imagined rollout 优化，最大 horizon 32，actor EMA 用于评测。默认 8192 环境、20000 iter；200 Hz 物理步/decimation 4 = 50 Hz 策略，motion tracking 的 22 维关节输出经过动作处理；不等于真机电机伺服频率。

作者报告 10 条训练动作各 128 条试验、seed42；nominal（仍有物理随机化和观测噪声）1195/1280=93.36%，额外扰动1105/1280=86.33%，存活比例95.0%/90.7%；每回合首帧保持 1 秒，仅计首次 episode；丢笔或位置/倾角超 5.5cm/65° 失败，无数值异常剔除。真机 D435+SAM3+FoundationPose 仅演示，未公布等量真机成功率。独立核对 per-clip 总和与频率、30 个选取 Python 文件 AST 解析通过；没有重训或闭环运行。

## 工程与风险

官方仓库含 10 条 .npz、仿真源码和 ref_model.pt 入口；先使用 --smoke（64 env×2 iter）核对本地栈，再评测 checkpoint；无真实硬件部署入口，不能称全链路开源。

世界模型 imitation 质量取决于数据、标定、接触与扰动覆盖。训练集成功率不能外推新动作或真机。SAM3 与 FoundationPose、IsaacLab 等依赖单独核对许可；真机应核对硬件限制与安全。
