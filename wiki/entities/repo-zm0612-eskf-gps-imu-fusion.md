---
type: entity
status: complete
project_id: repo-zm0612-eskf-gps-imu-fusion
updated: '2026-12-10'
tags:
- repo
- github
summary: zm0612/eskf-gps-imu-fusion 的独立仓库级详情；本站归类为多传感器估计，记录其上游入口、可见文档及验证边界。
code: https://github.com/zm0612/eskf-gps-imu-fusion
repository_owner: zm0612
original:
- ../../sources/repos/repo-zm0612-eskf-gps-imu-fusion.md
sources:
- ../../sources/repos/repo-zm0612-eskf-gps-imu-fusion.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# eskf-gps-imu-fusion 仓库详情 | zm0612/eskf-gps-imu-fusion

## 一句话定义

`zm0612/eskf-gps-imu-fusion` 是多传感器估计导航下的独立项目。维护方在 GitHub 将其描述为：误差状态卡尔曼ESKF滤波器融合GPS和IMU，实现更高精度的定位

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| README | Read Me | 维护者给出的仓库用途与入口说明 |

## 为什么重要

按仓库身份归档，区分 `zm0612/eskf-gps-imu-fusion` 的资料、依赖和发布范围与同主题的论文或分支。 上游将默认分支标为 `main`。

## 核心机制与资料入口

仓库是从记录文件读取数据的 C++ 示例，不是 ROS 在线节点。主程序接收 YAML 和数据目录；运行循环以 50 ms 以内的首对观测初始化，根据队首时间推进 IMU 预测，并在处理 GPS 时按配置执行位置校正。误差状态包含位置、速度、姿态及两类 IMU 偏置。源码的起始速度取自记录中的 true_velocity，因此不能把样例当作完全不依赖参考数据的自主初始化。输出 TUM 格式的融合、GPS 和参考轨迹供离线比较；未运行数据回放。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant App as gps_imu_fusion
    participant Flow as ESKFFlow
    participant Filter as 误差状态滤波器
    App->>Flow: 读取配置与传感器记录
    Flow->>Filter: 用首对近时观测初始化
    loop 两个观测缓冲均未耗尽
        Flow->>Filter: 按时间推进 IMU 预测
        opt 到达 GPS 处理分支且启用校正
            Flow->>Filter: 用位置观测更新误差并注入
        end
        opt 处理 GPS 记录
            Flow->>Flow: 写出三条 TUM 轨迹
        end
    end
```

## 工程实践

核对设备时钟、坐标系、外参和输入噪声；轨迹评估注明对齐方法。

## 局限

本页基于固定版本的上游资料；文档核对不是运行验证。未安装依赖、下载权重或做仿真、硬件验证；未核对许可条款时也不据此判断可商用。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/zm0612/eskf-gps-imu-fusion)
- [核对的 README](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/readme.md)
- [档案与版本信息](../../sources/repos/repo-zm0612-eskf-gps-imu-fusion.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
