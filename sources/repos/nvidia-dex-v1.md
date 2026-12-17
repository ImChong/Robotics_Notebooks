# NVlabs/Dex 1.0.0 官方发布归档

- **链接：** <https://github.com/NVlabs/Dex>
- **版本：** release/1.0.0，`03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1`。
- **核对范围：** 官方 README、[核心手册](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/docs/manual/tutorial-deploy.md)、[运行入口](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/src/dextrah/deployment/program/host.py)与发布许可证；未执行训练、仿真或真机。
- **通读：** 已完成
- **许可：** [NVIDIA License](https://github.com/NVlabs/Dex/blob/03df2eb0cca1c6830a54d78fb0ed7bfabafc74c1/LICENSE) §3.3 将使用限于 NVIDIA 处理器上的非商业研究或评估，不能按 Apache/MIT 式开源理解。

把场景、传感器、奖励和动作组装为按需取值的任务图，训练和部署复用同一声明。

利用仿真特权状态训练 PPO 教师，再用 DAgger 将行为蒸馏到立体视觉或视触觉学生。训练保存部署计划、各端口形状与类型、声明摘要和检查点；部署主机按记录重建节点并检查接口。

ADEPT 的公开配方覆盖 Rizon–Sharpa FMB 插入的物体重定向预训练、BC/PPO 后训练与视觉或视触觉蒸馏。仓库内部署接仿真 plant，不含真机路径；洗碗架任务不在维护配方中，也未确立论文实验所用代码版本。
