# ActiveMoMa 官方代码、权重与数据

- **原文：** [Gamma-Robot/ActiveMoMa](https://github.com/Gamma-Robot/ActiveMoMa)。
- **固定版本：** [0a037e5](https://github.com/Gamma-Robot/ActiveMoMa/tree/0a037e54ec3e8f5e62519f4c658fc5709138f8a7)。
- **核对范围：** README、下载与训练说明，仿真启动、试次循环、JSON 工具调用解析和 S1 部署入口；仅做静态核对。
- **通读：** 已完成

- [模型卡](https://huggingface.co/GammaRobotics/ActiveMoMa)：约 175 MB FP32 LoRA 适配器，不包含 Qwen3-VL-8B-Instruct 底座。
- [数据卡](https://huggingface.co/datasets/GammaRobotics/ActiveMoMa-Data)：1,421 个训练侧失败状态与 154 个决策测试状态，不等于 1,575 条完整任务轨迹。决策测试提供储存回复和评分入口。
- 代码 MIT；适配器与数据 CC BY-NC 4.0。仿真另需 BEHAVIOR-1K 资产；真机另需 Astribot S1 平台与感知、规划服务。
