# NVlabs/Fabrics 1.0.0 官方发布归档

- **链接：** <https://github.com/NVlabs/Fabrics>
- **版本：** release/1.0.0，`18999ed1b7da2a353ec62358aaa250efe1d0fd85`。
- **核对范围：** 官方 README、[核心手册](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/docs/manual/concepts.md)、[运行入口](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/docs/manual/examples/first_fabric.py)与发布许可证；未执行训练、仿真或真机。
- **通读：** 已完成
- **许可：** [NVIDIA License](https://github.com/NVlabs/Fabrics/blob/18999ed1b7da2a353ec62358aaa250efe1d0fd85/LICENSE) §3.3 将使用限于 NVIDIA 处理器上的非商业研究或评估，不能按 Apache/MIT 式开源理解。

将关节或掌部目标与已配置的避障、限位约束转成关节加速度。

从关节位置与速度出发，任务映射定义掌部、关节限位和碰撞球空间；在各空间计算度量及力，再通过映射回拉到关节空间，并由积分器推进状态。Warp 与 PyTorch 支持整批计算。

CPU 示例积分四套 Franka 的模型状态，不需要 Isaac Sim；仓库也有 Isaac Lab 示例。控制器稳定性、已建模碰撞和限位约束不等于整机安全认证；真机仍须验证几何、延迟、接触与硬件保护。
