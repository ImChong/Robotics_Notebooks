# SOFT-VLA：无本体测量的软体机器人控制 / SOFT-VLA: Vision-Language-Action Policy for Proprioception-free Soft Robot Control and Continual Manipulation

- **原文：** [arXiv:2612.28667v1](https://arxiv.org/html/2612.28667v1)。
- **作者：** Nilay Kushawaha、Carlo Alessi、Satvik Sharma、Lorenzo Natale、Egidio Falotico、Fares Abu Dakka。
- **核对范围：** §I–VI：模拟器、网络结构、控制频率、气压通道、数据划分和消融；HTML 未列独立附录。
- **通读：** 已完成
- **未获得的独立材料或局限：** MuJoCo 单一构型、三个物体；无实物精度验证。未核实独立代码。

## 技术与实验核对

跟踪任务用未来目标图像，抓放用文本；视觉、条件和压力命令经融合构成 512D 或 768D 输入表示。动作头给 10×7 气压增量（六个臂腔、一夹爪）。执行 20 Hz，每次只用前五拍，名义重规划 4 Hz。

仿真六种留出形状，平均 1.60 mm；依次学习三物体抓放后达 83.3%。抓放 497 条成功示范按回合分割；三个随机初始化及分割配置。
