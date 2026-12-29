# Nav2 AMCL Humble 固定源码核对

- **源码：** <https://github.com/ros-navigation/navigation2/tree/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl>
- **版本：** ROS 2 Humble Nav2 1.1.18，tag 1.1.18 → 1c68c212db01f9f75fcb8263a0fbb5dfa711bdea（git ls-remote 与 package.xml 核对）；这是固定参考版本，不冒充用户安装版本或 Humble 最近提交。
- **许可证：** nav2_amcl package.xml LGPL-2.1-or-later，bringup launch 文件 Apache-2.0；按各文件许可核对。
- **核对范围：** README、package.xml、CMakeLists、main.cpp、amcl_node.cpp/hpp 及运动插件、三 laser model、pf.c、kd-tree、Gaussian sample、pose vector、map 距离场/射线、laser 实现与头文件、localization_launch.py 和参数 YAML 中 AMCL 段。通过 GitHub 固定 commit 逐个读取，核心实现逐段核查。没有启动 ROS2、仿真或真机。
- **通读：** 已完成

| 文件（固定 commit） | 行数（换行符计） | Git blob SHA |
|---|---:|---|
| [README.md](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/README.md) | 4 | `7215500919a0833d235fb73908d034ab36ff185b` |
| [package.xml](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/package.xml) | 45 | `35fc17cec919e5a1e9c17c092641a12116945e6f` |
| [CMakeLists.txt](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/CMakeLists.txt) | 114 | `3a5836ab2dbb20205f36eae3618d2e2e5ff16b6d` |
| [src/main.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/main.cpp) | 30 | `ac14836b786e54dd5ae77f2800fc6808cadf595a` |
| [src/amcl_node.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/amcl_node.cpp) | 1629 | `0fa2f94c54a501893eaa862eb956d9fc8d7f4252` |
| [src/pf/pf.c](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/pf/pf.c) | 646 | `9d1f5a8289200c3ffe9b8d142289a4c205f0510c` |
| [src/motion_model/differential_motion_model.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/motion_model/differential_motion_model.cpp) | 117 | `228b66057a0c14e31b62d1f22403af0bdd14c64f` |
| [src/motion_model/omni_motion_model.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/motion_model/omni_motion_model.cpp) | 94 | `969fb7f0d6c37d377961c79229f40650cc933030` |
| [src/sensors/laser/likelihood_field_model.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/sensors/laser/likelihood_field_model.cpp) | 146 | `1148c2828dbfa20a2052b0c540c5c6029630961d` |
| [src/sensors/laser/likelihood_field_model_prob.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/sensors/laser/likelihood_field_model_prob.cpp) | 254 | `99efa793f875ab35063469947cd56832eb6bff5e` |
| [src/sensors/laser/beam_model.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/sensors/laser/beam_model.cpp) | 136 | `b6f281cbf7892da2baa8e07a380df2e6ab223375` |
| [src/pf/pf_kdtree.c](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/pf/pf_kdtree.c) | 462 | `7b27f2f0f595b7d6c16d15a1abf6a259062c1775` |
| [nav2_bringup/params/nav2_params.yaml](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_bringup/params/nav2_params.yaml) | 350 | `81dfc981a83c8372da4e4744c4f6cbf4002d2f5b` |
| [nav2_bringup/launch/localization_launch.py](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_bringup/launch/localization_launch.py) | 192 | `f5b3e3f1f26053d28bd49b75fb3a2e6967e1cba3` |
| [src/map/map_cspace.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/map/map_cspace.cpp) | 213 | `ce66baf1a566fc547546ca6d2f1c3a53070aebe8` |
| [src/map/map_range.c](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/map/map_range.c) | 118 | `761f216d39c61fd52dcb3d0ef119278003c89237` |
| [include/nav2_amcl/amcl_node.hpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/include/nav2_amcl/amcl_node.hpp) | 398 | `030a85f38cd548e7dc0fd86459b05e158ae2fe74` |
| [include/nav2_amcl/pf/pf.hpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/include/nav2_amcl/pf/pf.hpp) | 200 | `c4759d06b48abc0f7e16bb3c528dc67c70a1ee59` |
| [src/pf/pf_pdf.c](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/pf/pf_pdf.c) | 149 | `98a7748ffac3642cfd3d72f4484284dbcadaab21` |
| [src/pf/pf_vector.c](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/pf/pf_vector.c) | 270 | `00fa38406075c2b5bceb458e1262ae7be3fa9d12` |
| [src/map/map.c](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/map/map.c) | 65 | `a4528cc663cefbd62de73e13ff810dc989c5ea92` |
| [src/sensors/laser/laser.cpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/src/sensors/laser/laser.cpp) | 73 | `9059179874dfee83444092fb11521c029dc54062` |
| [include/nav2_amcl/map/map.hpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/include/nav2_amcl/map/map.hpp) | 138 | `c9557efa0b07e25f5f4174d0eb9bfde242844065` |
| [include/nav2_amcl/sensors/laser/laser.hpp](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/include/nav2_amcl/sensors/laser/laser.hpp) | 210 | `edc4124128487481c8b8f40a1496b891842bc421` |
| [plugins.xml](https://github.com/ros-navigation/navigation2/blob/1c68c212db01f9f75fcb8263a0fbb5dfa711bdea/nav2_amcl/plugins.xml) | 8 | `8a52d816963d9efd57e4c639c4ec32cb75aa045f` |

## 调用路径和差异

- launch: `localization_launch.py` lifecycle_nodes=`map_server,amcl`；非组合执行文件由 CMake/main.cpp 建立 AmclNode、spin；组合插件为 `nav2_amcl::AmclNode`。构造器申明参数，生命周期 configure 初始化 TF、滤波器和订阅、服务、运动插件；activate 开启发布并应用初始位姿。
- `mapReceived / handleMapMessage / convertMap` 将 OccupancyGrid 0/100/其他变成自由/占据/未知；`NEW_UNIFORM_SAMPLING=1` 保存自由网格向量。map QoS reliable/transient-local。
- `initMessageFilters → laserReceived` 以 scan 时间戳 TF 获取 base 在 odom 位姿，等待 active/map/extrinsics。阈值比较 |dx| 或 |dy| 而非平移范数，或 |dYaw|，force_update 可触发；首次观测初始化 odom/更新标志。运动模型按 plugin 名加载，随后 `updateFilter` 转换 scan bearing 和 range，再调用传感器。
- `BeamModel::sensorFunction` 地图 Bresenham 预测距离，四分量；`LikelihoodFieldModel` 用端点到最近占据格的截断距离；这两种聚合 p=1+Σpz³（代码非严格乘积、Gaussian 未乘归一化常数），prob 变体 Σlog(pz) 后 exp 及可选 beam skip，仅 converged 才生效。两种 field 忽略 max-range 和 NaN。概率变体使用 ceil(N/max_beams)；普通 field 使用 floor((N−1)/(max_beams−1)) 且至少1，实际采样束数可略超设置。
- `pf_update_sensor` 归一化、快慢权重 EMA；`pf_update_resample` 按累计权重分布线性检索采样，概率 max(0,1−w_fast/w_slow) 全图自由空间随机补样。没有 Mixture-MCL 的按 scan 特征条件密度树。默认快慢 alpha 均0，非自动恢复已启用。若补样概率正则重置平均值；零总权重恢复均匀权重。
- `pf_kdtree_alloc` 固定 0.5m×0.5m×10deg bin、叶子数动态供 `pf_resample_limit`；`pop_err=pf_err`、`pop_z=pf_z` 直接传入，后者虽默认0.99，却代入正态分位数公式，不能宣称默认99%置信。k≤1 返回最大数；停止条件为样本数严格大于阈值（同时受 max 限制）。
- `getMaxWeightHyp` 选最大权重簇均值；`publishAmclPose` 输出全体粒子总体 covariance（x/y 与 yaw），不是该簇 covariance；`calculateMaptoOdomTransform` 使用同 scan 时间 odom 变换计算 map→odom，`sendMapToOdomTransform` stamp+transform_tolerance 后发布，未更新可重发旧 TF；无已知初始姿态时阻止 pose/TF 发布。同名 TF 单一发布者是集成要求。
- 1.1.18 代码未声明 Rolling 的 random_seed/introspection_mode 等参数。pf_alloc 以 time(NULL) 播种，而 pf_pdf_gaussian_alloc 还调用 srand48(++pf_pdf_seed)，不能以这个版本保证可配置重放种子。save_pose_rate 虽申明并换算 period，但该版本未找到运行时定期保存调用，cleanup(set_initial_pose)更新 initial_pose 参数；不宣称已持久化到磁盘。

映射：[Nav2 AMCL](../../wiki/entities/nav2-amcl.md)。
