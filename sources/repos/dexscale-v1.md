# NVlabs/DexScale 1.0.0 官方发布归档

- **链接：** <https://github.com/NVlabs/DexScale>
- **版本：** release/1.0.0，`333a34ff0a60efd3ba37654d364e2381f994e14f`。
- **核对范围：** 官方 README、[核心手册](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/docs/concepts/architecture.md)、[运行入口](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/src/dex_scale/runners/rollout.py)与发布许可证；未执行训练、仿真或真机。
- **通读：** 已完成
- **许可：** [NVIDIA License](https://github.com/NVlabs/DexScale/blob/333a34ff0a60efd3ba37654d364e2381f994e14f/LICENSE) §3.3 将使用限于 NVIDIA 处理器上的非商业研究或评估，不能按 Apache/MIT 式开源理解。

把仿真采集、节点本地 GPU replay 和学习器拆成可分别管理的进程。

学习器消费本节点经验、更新后发布策略；跨节点同步梯度而不是 replay 载荷。

部分配置在更新边界生效；替换采集器后旧奖励轨迹仍可能留在缓存；在线改参不等于弹性扩缩容。
