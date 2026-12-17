# NVlabs/DexRL 1.0.0 官方发布归档

- **链接：** <https://github.com/NVlabs/DexRL>
- **版本：** release/1.0.0，`ea404ae5d95c3c283f44be3d04e629811fd97989`。
- **核对范围：** 官方 README、[核心手册](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/docs/manual/architecture.md)、[运行入口](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/scripts/train.py)与发布许可证；未执行训练、仿真或真机。
- **通读：** 已完成
- **许可：** [NVIDIA License](https://github.com/NVlabs/DexRL/blob/ea404ae5d95c3c283f44be3d04e629811fd97989/LICENSE) §3.3 将使用限于 NVIDIA 处理器上的非商业研究或评估，不能按 Apache/MIT 式开源理解。

用命名张量和 YAML 拼装策略网络，并将算法、回放规则与训练运行方式分开。

PPO、SAC、TD3、DAgger 与 SAPG 对应不同任务配方和存储要求。单进程先解析环境形状、绑定算法张量声明，再由 LocalCollector 写 SlotBuffer，学习器读数据更新策略并保存元数据和检查点。

可在 Isaac Lab 本地独立运行；torchrun 模式每个 rank 持有本地环境与缓存，不等于 DexScale 的独立采集进程。官方 Ant 短训是 smoke，不是灵巧手任务效果验证。
