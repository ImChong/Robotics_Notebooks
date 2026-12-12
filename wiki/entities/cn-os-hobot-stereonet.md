---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-09-06
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: hobot-stereonet
code: https://github.com/D-Robotics/hobot_stereonet
original: ../../sources/repos/hobot_stereonet.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/hobot_stereonet.md
summary: "地瓜机器人 开源项目 hobot_stereonet（工程与工具）：从双目图像实时估计深度，为机器人三维感知、避障和操作提供环境几何输入。…"
institutions:
  - d-robotics
---

# hobot_stereonet

## 一句话定义

**hobot_stereonet** 是 [地瓜机器人](https://github.com/D-Robotics) 公开的 **工程与工具** 开源项目：从双目图像实时估计深度，为机器人三维感知、避障和操作提供环境几何输入。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第四层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

ROS 2 组件接收组合双目和两侧内参，预处理后将 NV12 左右图送入 D-Robotics BPU，再从模型输出恢复视差。源码区分针孔、等距/柱面等投影模型的视差转深度；输出深度、相机参数及可选点云，不含避障决策或机器人控制。

```mermaid
flowchart LR
  A[左右图与标定] --> B[尺寸与极线校正]
  B --> C[BPU 双目网络]
  C --> D[视差及可选不确定度]
  D --> E[相机模型转深度]
  E --> F[深度和可选点云话题]
```

## 工程实践

- 先按 README 选择 RDK 机型、模型和相机路径；同步校验左右顺序、时间戳和 CameraInfo 再看点云。
- 默认在线双线程限队列并丢帧，单线程在线走异步任务。发布前还会丢未严格递增的结果时间戳。
- 量测要分清输入采集、BPU、发布三段，不能用显示帧率推导最坏时延。

## 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 源码运行时序图

入口：`ros2 launch hobot_stereonet stereonet_model_web_visual.launch.py`（内部 include `launch/stereonet_model.launch.py`，启动可执行文件 `stereonet_model_node`，即 `CMakeLists.txt` 里 `rclcpp_components_register_node` 注册的 `stereonet::StereoNetNode`；下图为 `infer_thread_num=2` 默认值、`use_local_image_flag=False` 的在线路径）

```mermaid
sequenceDiagram
    participant L as stereonet_model_web_visual.launch.py
    participant Cam as mipi_cam（外部包，双目拼接 /image_combine_raw）
    participant N as StereoNetNode（stereonet_component.cpp）
    participant IT as infer_function 线程 x2
    participant P as StereonetProcess（stereonet_process.cpp）
    participant BPU as hbDNN（BPU 推理）
    participant PT as publish_function 线程
    participant V as pointcloud_web_viewer（外部包）

    L->>N: Node(stereonet_model_node) + 参数
    L->>Cam: include mipi_cam_dual_channel.launch.py
    L->>V: include pointcloud_web_viewer.launch.py
    Note over N: 构造函数顺序：set_node_params、set_subscription_publisher、set_dnn_model、publish_static_tf、set_worker_threads
    N->>P: init(model_path, post_version) 即 hbDNNInitializeFromFiles
    N->>IT: 启动 infer_thread_num 个线程
    N->>PT: 启动 publish_thread_
    Cam->>N: /image_combine_raw 与 left/right camera_info
    N->>N: camera_info_callback 填充 camera_intrinsic_
    N->>N: stereo_image_callback（内参有效后）丢旧帧并入队 input_image_queue_
    IT->>IT: wait_dequeue_timed 取帧
    IT->>N: preprocess（缩放/校正，输出左右 NV12）
    IT->>P: forward_sync(left, right, uncertainty_th)
    P->>BPU: hbDNNInfer、hbDNNWaitTaskDone
    P->>P: postprocess 得到 disp、uncert
    IT->>P: disparity_to_depth(disp, depth, intrinsic)
    IT->>PT: pub_data_queue_.put(timestamp, pub_data)
    PT->>N: publish_depth_image、publish_pointcloud2、publish_visual_image 等
    N->>V: /StereoNetNode/stereonet_pointcloud2、stereonet_visual
```

图依据：D-Robotics/hobot_stereonet@9490cd7，读过 `README.md`、`CMakeLists.txt`、`launch/stereonet_model_web_visual.launch.py`、`launch/stereonet_model.launch.py`、`src/stereonet_component.cpp`、`src/stereonet_process.cpp`（`init`/`forward`/`forward_sync`/`forward_async` 及其调用处）；`mipi_cam` 与 `pointcloud_web_viewer` 为外部包，仅按 launch 引用画出，内部未读。`infer_thread_num=1` 时走 `forward_async` 路径，图中未画。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [立体匹配基础模型与基准生态](../methods/stereo-matching-foundation-models.md)：对照相关方法与适用场景。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：对照相关方法与适用场景。

## 参考来源

- [hobot_stereonet 源码归档](../../sources/repos/hobot_stereonet.md)（<https://github.com/D-Robotics/hobot_stereonet>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)
- 源码核对（2026-12-12）：D-Robotics/hobot_stereonet@9490cd7，读过 README.md、CMakeLists.txt、launch/stereonet_model_web_visual.launch.py、launch/stereonet_model.launch.py、src/stereonet_component.cpp、src/stereonet_process.cpp；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [地瓜机器人 官方组织](https://github.com/D-Robotics)
