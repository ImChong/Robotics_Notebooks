# Unitree H1 Humanoid Robot Whitepaper & Specifications

- **资料身份：** [原笔记（2026-04-21）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/ecaea22b9df92b15818b2ad3a282c532100cb264/papers/_archived/12_Hardware_Design/Unitree_H1_Whitepaper/Unitree_H1_Whitepaper.md)在开头说明依据厂商 H1 / H1-2 公开规格整理。“Whitepaper”沿用笔记标题，未找到另行发布的同题论文或独立白皮书。
- **原始资料：** [宇树 H1 / H1-2 产品参数表](https://www.unitree.com/h1/)，动态网页，无独立版号，2026-12-22 查阅。
- **核对范围：** 通读归档笔记、官方规格全文与表后说明。逐列核对关节构型、重量、膝关节扭矩、速度、电池和计算配置。另核官方 SDK2 的 H1 接口与 H1-2 踝关节说明。
- **通读：** 已完成
- **入库日期：** 2026-06-07
- **分类：** [12_Hardware_Design](../../wiki/overview/paper-notebook-category-12-hardware-design.md)
- **知识节点：** [H1 / H1-2 硬件规格笔记](../../wiki/entities/paper-notebook-unitree-h1-whitepaper.md)

## 版本差异

官网分列 H1（约 47 kg，单腿 5、单臂 4 自由度）和 H1-2（约 70 kg，单腿 6、单臂 7 自由度）。两者均列 864 Wh 与约 360 N·m 膝关节极限扭矩。网页列 Orin NX 为选配，不能按笔记推断标配算力、续航小时数或特定相机型号。

## 官方开发资料

[SDK2 归档](../repos/unitree_sdk2.md)另有早期版本记录。本次按 `e4b2c08` 读取 [构建说明](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/README.md)、[H1 构建目标](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/example/h1/CMakeLists.txt)、[高层客户端示例](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/example/h1/high_level/h1_loco_client_example.cpp)、[状态查询实现](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/include/unitree/robot/h1/loco/h1_loco_client.hpp#L42-L52) 和 [H1-2 并联踝说明](https://github.com/unitreerobotics/unitree_sdk2/blob/e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97/example/h1/README_zh.md)。接口与示例公开，未在真机运行。
