# MEgoVista: Multi-view Ego-aware Motion Estimation for Metric 4D Hands and Head in the Wild（真实场景中公制四维手部与头部运动的多视角自我感知估计）：一手资料核对

- **一手原文：** <https://arxiv.org/pdf/2609.16684v1>
- **核对范围：** arXiv 固定版本，§4–5、表 1–3、Fig. 3
- **通读：** 已完成

表 2 的头部轨迹在每个采集日做手眼对齐；ORB-SLAM3 行使用离线精化轨迹，表 3 双手与头部不是同一误差口径。

记录比例对齐、离线修正及人手身份，区分轨迹抖动与真值误差。

同传感器、同分段和同动作捕捉条件才可比较；不能把世界坐标重建误差等同闭环政策成功率。
