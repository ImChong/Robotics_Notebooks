# Design and Attitude Control of an Underwater Quadruped Robot（arXiv:2609.09217）

> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.09217>
- **项目页：** https://ntnu-arl.github.io/underwater-quadruped/
- **代码：** https://github.com/ntnu-arl/uw-quadruped-cad
- **开源状态：** 部分开源
- **入库日期：** 2026-09-10
- **索引来源：** [wechat 11篇盘点](../blogs/wechat_embodied_station_11_papers_vlm_manipulation_2026-09-10.md)
- **一句话说明：** POM 防水电机壳+密封件+简化流体模型；SO(3) 误差闭环控制 roll/pitch/yaw；水箱真机验证。

**对 wiki 的映射：** [paper-underwater-quadruped-attitude-control](../../wiki/entities/paper-underwater-quadruped-attitude-control.md)

## 固定原文核对

- **原文版本：** <https://arxiv.org/pdf/2609.09217v1>（16 页）
- **核对范围：** 全文模型、Power-Recovery 机制、仿真/水池和表 1、讨论。
- **通读：** 已完成

表 1 的单轴/多轴姿态跟踪来自泡沫浮块悬挂以限制深度的实物；非自由游动轨迹。计算性能指标时使用居中 3 s 移动平均，保留滤波对响应时间的影响。

边界：固定水深且横向运动不受评测；省略附加质量和腿动力学，故模型不能直接解释流体扰动下的定位或水下轨迹精度。
