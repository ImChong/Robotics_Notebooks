# Scaling Touch for Robot Dexterity through Simulation

> 一手资料归档：NVIDIA 与 Sharpa 项目技术文章。

- **作者：** Jessica Yin（NVIDIA）、Lei Su（Sharpa）领衔；合作人员来自 NVIDIA Dex、Newton、Isaac Lab 与 Sharpa，完整名单见原文 Citation。
- **类型：** site / technical report（项目技术页；页面标注 Paper (soon)）
- **原文：** <https://tactilesim.github.io/>
- **入库日期：** 2026-12-12
- **核对范围：** 正文、图 1–10、标定、使用方式、人手数据示例、FAQ 的对照设置与吞吐、引用列表；未将尚未发布的论文记为已读。
- **通读：** 已完成

## 原文核对

- **图 2、图 8：** 指腹和物体的 SDF 给出体内压力场；接触区域中双方压力相等的面，为求解器和触觉信号共享的物理模型。求解器用该面计算力与力矩；触觉点沿未变形表面内法线求压力平衡位置，用距离表示法向变形。
- **图 3–5：** 1 N 静态压入检验跨几何一致性；旋动螺钉与保持受扰梁检验变形加权中心和求解器压力中心是否同步。对照分别采用 mjlab 与 PhysX/TacMap；FAQ 另列调整刚度和求解设置的结果。
- **图 6–7：** 四组仿真成功率 85–87%；真机 Lego 每种输入 20 次，连续变形 16/20、接触点加力 11/20、二值触觉 6/20、无触觉 1/20。还有本体感知与腕部相机输入。
- **图 9–10：** 用多种压头记录超过 30,000 次压入。外置力传感器测力；变形标定目标由压头位姿计算，不是逐点直接测量。原文标定区间绑定特定 Sharpa Wave 资产、Newton 1.9 与默认接触约简。
- **FAQ：** 一张 RTX 6000 Ada（48 GB）、2,048 个并行世界、每策略步读取五张 240×240 图，在手内旋转任务上相对 PhysX/TacMap，完整仿真步吞吐约 5.4 倍，触觉采样约 23 倍，显存低约 19%。这不是单机器人控制时延或跨任务结论。

## 参考来源

- [项目主页、互动图与 FAQ](https://tactilesim.github.io/)
- [Newton：Hydroelastic Contacts](https://newton-physics.github.io/newton/stable/concepts/hydroelastic.html)
