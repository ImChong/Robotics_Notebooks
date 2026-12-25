# FastWhirl 官方源码与复现边界

- **链接：** <https://github.com/JiajuYin/FastWhirl>
- **版本：** [c5277d45340722f916112b385b59be3e151131b6](https://github.com/JiajuYin/FastWhirl/tree/c5277d45340722f916112b385b59be3e151131b6)
- **论文：** <https://arxiv.org/abs/2612.39492v1>
- **项目：** <https://fastwhirl.github.io/>
- **核对范围：** 固定树、README、train/eval/export_actor、trainer/networks/geometry/sensors、envs/actions/adapter/rewards/commands、multi/sphere YAML、eval19 manifest 与 submodule 链接；核心执行路径静态阅读，未安装 Isaac Sim 或使用 GPU。
- **通读：** 已完成

## 源码路径
- README 标 BSD-3-Clause，训练要求 Isaac Lab v3.0.0/Isaac Sim6.2.0.0/Newton1.6.1/Warp1.17.0；单5090 32GB bf16、CUDA Graph、torch.compile；不能从论文速度外推3070。
- scripts/train.py 建环境、adapter、replay、FastWhirlTrainer，收真实仿真转移，warmup后 joint updates、保存 EMA；trainer.wm_update 各 member 单独 sample，mask reset，8-step robust loss，重新几何监督；imagine 恢复 RNG 共享噪声，两支独立闭环，Twin-MinG，critic target 起点平均，后续分配样本；policy_update 反传并clip。
- networks.py Actor 用 B×10×124 历史，经 RunningNorm/MLP→21 bounded tanh output；sensors.observe 构建归一化关节位置、4步动作历史、目标旋转、基座位置、剩余时间、物体 pose features，含延迟/噪声模拟。WM 57-state+21 target+42 tracking features+300 geometry+context→54 delta。不把特权/mesh传actor。
- scripts/eval.py 从 checkpoint 载入 actor、固定噪声，无探索，在 adapter 循环计数 completed trials、successes/drops/zero-goal timeouts、per-object SR1/3/5；公开 eval19=10 seen+9 unseen，不等于论文15 unseen。未见已训练策略 .pt/.onnx 发布；scripts/export_actor.py 需 checkpoint，导出 FP32 TorchScript 与 JSON protocol，随机 batch1/7对照原 actor；并非真机驱动部署脚本。RevoSysID 为另仓 submodule，README 称预拟合参数位置；未将该另仓当作策略部署。
