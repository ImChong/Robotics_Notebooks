# NVIDIA Jetson Orin NX（产品页）

- **核对范围：** 已核查并读取官方/一手页面全文（https://developer.nvidia.com/embedded/jetson-orin，HTTP 200 可读文本 39962 字符）。
- **通读：** 已完成

> 来源归档

- **标题：** NVIDIA Jetson Orin / Orin NX
- **类型：** site / hardware
- **链接：** <https://developer.nvidia.com/embedded/jetson-orin>
- **厂商：** 英伟达（NVIDIA）
- **入库日期：** 2026-08-04
- **一句话说明：** Jetson Orin 系列边缘 AI 模组产品线入口；Orin NX 面向机器人机载推理（四足 VLN/感知常见算力板）。
- **沉淀到 wiki：** [`wiki/entities/jetson-orin-nx.md`](../../wiki/entities/jetson-orin-nx.md)

## 为什么值得保留

- 课程与真机部署（Go2 / 语义建图 / VLA 机载）反复出现 **Orin NX**；需要独立硬件实体页承载功耗、接口与软件栈指针，而非散落在论文脚注。
- 与桌面 **RTX 4070** 工作站形成「机载推理 vs 离板训练/重模型」分工。

## 开源 / 软件栈提示

- 硬件闭源；软件侧常用 **JetPack / Isaac ROS / TensorRT / ONNX Runtime**。
- 相关本库实体：[nvidia-jetson](../../wiki/entities/nvidia-jetson.md)、[findanything](../../wiki/entities/findanything.md)、[isaac-ros-visual-slam](../../wiki/entities/isaac-ros-visual-slam.md)、[jetson-orin-nx](../../wiki/entities/jetson-orin-nx.md)。
