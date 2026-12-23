---
type: entity
project_id: scenefields
arxiv: "2612.23382"
project: https://research.nvidia.com/labs/lpr/scenefields/
code: https://github.com/NVlabs/scenefields
weights: https://huggingface.co/nvidia/scenefields
status: complete
updated: 2026-12-22
tags: [paper, robotics, nvidia]
summary: "共享双目网络估计视差并输出物体、机器人掩码；用校准与位姿融合带实例信息的 TSDF，再分别提供抓取点云和规划 ESDF。"
original:
  - ../../sources/papers/scenefields-arxiv-2612-23382.md
sources:
  - ../../sources/papers/scenefields-arxiv-2612-23382.md
  - ../../sources/repos/scenefields.md
  - ../../sources/sites/scenefields-project.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/stereo-matching-foundation-models.md
---

# SceneFields：从双目感知构建抓取与碰撞查询共用的地图 / SceneFields: Fast Scene Representation for Robotic Manipulation

## 一句话定义

共享双目网络估计视差并输出物体、机器人掩码；用校准与位姿融合带实例信息的 TSDF，再分别提供抓取点云和规划 ESDF。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| TSDF | Truncated Signed Distance Field | 融合观察到的表面与几何属性 |
| ESDF | Euclidean Signed Distance Field | 按需生成供规划查询的距离网格 |
| ROI | Region of Interest | 限定掩码解码区域 |

## 为什么重要

精确抓取需要细表面，实时规划需要快距离查询。两者共用地图，却不用绑定同一个体素大小。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 英伟达（NVIDIA Learning and Perception Research） |
| 作者 | Balakumar Sundaralingam、Adithyavairavan Murali、Stan Birchfield |
| 版本 | [arXiv:2612.23382v1](https://arxiv.org/abs/2612.23382v1) |
| 项目主页 | [官方页面](https://research.nvidia.com/labs/lpr/scenefields/) |
| 代码 | [官方仓库](https://github.com/NVlabs/scenefields) |
| 公开权重 | [模型卡](https://huggingface.co/nvidia/scenefields) |

## 核心原理

12M 参数共享特征模型在左右校正 RGB 上估视差，左图特征同时用于检测及实例、机器人掩码。测得基线和内参才能把视差换成米制光轴深度；外部相机位姿将观察放入同一地图。多视角与时间关联得到实例 ID，各活动体素在 GPU 收集有效视角后一并写入。实例通过投票更新；查询时分离目标、机器人、其他障碍，不必改存储。抓取从 TSDF 零交界附近取点；规划在独立分辨率网格播种后做距离变换。

### 流程总览

```mermaid
flowchart TD
  A["标定双目 RGB 和位姿"]
  A --> B["共享感知或单任务预测"]
  B --> C["融合稀疏实例 TSDF"]
  C --> D["查询表面和任务条件 ESDF"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as infer_and_map.py
  participant P as 可选独立预测器
  participant M as Mapper
  participant F as 输出目录
  loop 输入帧
    E->>P: 双目与标定或单目分割
    P-->>E: 视差或掩码等预测
    E->>F: 保存预测 NPZ 与预览
    opt 启用 CUDA 建图
      E->>M: integrate 有效米制深度与位姿
    end
  end
  opt 已初始化地图
    E->>M: compute_esdf 并渲染
    E->>F: 保存地图与汇总
  end
```

图对应公开示例的运行通路，不表示本次已经启动模型或真机。

## 工程实践

先用官网的校正双目和相机位姿契约检查离线数据。示例脚本的单路预测器可各自运行，有别于论文计时用的 SharedPredictor 联合前向；README 的 2 cm TSDF/4 cm ESDF 不是论文真机 5 mm/20 mm 配置。集成时额外检查薄障碍的距离场召回与未知空间策略；划分训练集时按物理场景分组，不能把同一场景的不同相机视角分到训练、测试两边。

## 评测与证据

RTX 5090、TensorRT、GPU 驻留输入的联合网络中位 4.12 ms。YAM 真机用 RTX 6000 Ada，已有图像至 ESDF 均值 9.73 ms，不含曝光及等帧。53 次已完成转移平均 5.93 秒，排除了此前失败与回原位，不是 53 次总尝试或持续吞吐。

## 与 nvblox 对比

在合成序列上，TSDF 与 ESDF 均用 5 mm 网格时，SceneFields 的深度到 ESDF 延迟中位数为 6.31 ms，nvblox 为 22.87 ms。将 SceneFields 的 ESDF 网格改为 30 mm 后，延迟为 0.35 ms，距离 MAE 为 27.77 mm，有效点集合也发生变化。选型时应分别看同分辨率耗时与粗化网格的精度代价。

## 结论

- 同一 TSDF 可以同时服务形状精度与规划延迟，独立调 ESDF 分辨率。
- 测薄物体、遮挡、失配与动态物体移动后的地图衰减，再决定部署。
- 单纯编译/推理耗时和机械臂完整作业周期分别验收。

## 局限与风险

相机位姿已知，并非自带 SLAM。相似或遮挡物体可能跨视角关联错，检测可能将大物体拆分；未知场景区域在论文 ESDF 的碰撞判断中按自由区处理，距离均值不能当作安全余量。仓库 Apache-2.0，模型使用 NVIDIA Open Model License，第三方数据各自授权。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [双目立体匹配模型](../methods/stereo-matching-foundation-models.md)

## 参考来源

- [论文全文与读到的范围](../../sources/papers/scenefields-arxiv-2612-23382.md)
- [源码归档](../../sources/repos/scenefields.md)
- [官网归档](../../sources/sites/scenefields-project.md)

## 推荐继续阅读

- [相关一手技术资源](https://github.com/nvidia-isaac/nvblox)
