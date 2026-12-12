# TOWR：一手资料核对

- **一手原文：** <https://github.com/ethz-adrl/towr/blob/d6c6787aba07302b44cb6e19b9356abdb34be594/README.md>
- **核对范围：** 固定 README、纯 CMake 接口、ROS 包装、变量和约束部分；沿用已钉住的源码调用核对
- **通读：** 已完成

纯 CMake 的 TOWR 提供变量、成本与约束；ROS 包装为交互和 RViz 展示层。README 明确示例组合可被增补。

测试优化器时分开检查求解可行性与真正跟踪误差。

规划轨迹可行不保证硬件执行，ROS 包装也不是优化算法本身。
