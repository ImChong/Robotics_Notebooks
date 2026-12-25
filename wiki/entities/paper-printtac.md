---
type: entity
project_id: printtac
arxiv: "2612.39576"
project: https://peppasaur.github.io/PrintTac/
code: https://github.com/Inception3D/PrintTac
status: complete
updated: 2026-12-25
tags: [paper, tactile-sensing, contact-rich, manipulation]
summary: "PETG双弹簧柔顺机构与5组三轴磁力计，单指低于35美元；跨实例力估计和无线手机示范支持四组接触任务。"
original: ../../sources/papers/printtac-arxiv-2612-39576.md
sources:
  - ../../sources/papers/printtac-arxiv-2612-39576.md
  - ../../sources/repos/printtac.md
related:
  - ../methods/tactile-impedance-control.md
  - ../methods/imitation-learning.md
---

# PrintTac：可复刻磁触觉指尖与无线UMI采集

[原文 arXiv:2612.39576v1](https://arxiv.org/abs/2612.39576v1) · [项目页](https://peppasaur.github.io/PrintTac/) · [官方源码](https://github.com/Inception3D/PrintTac)

## 一句话定义

采用可重复3D打印柔顺机构把接触力矩映射成磁场变化，手机同步记录磁触觉、视频和位姿供数据驱动操作。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| UMI | Universal Manipulation Interface | 手持示范接口 |
| PETG | Polyethylene Terephthalate Glycol | 弹性结构材料 |
| FEA | Finite Element Analysis | 有限元分析 |
| MAE | Mean Absolute Error | 平均绝对误差 |

## 为什么重要

铸造弹性体制作差异、传感器替换与示范采集成本制约规模。磁触觉核心与可换接触面分离，可比较跨设备迁移，而不是把每个传感器重新标定。

## 核心原理与流程总览

```mermaid
flowchart LR
 A[接触载荷] --> B[PETG柔顺机构与磁体]
 B --> C[五组三轴磁力计]
 C --> D[ESP32 UDP至iPhone]
 E[ARKit与双相机] --> F[手机记录]
 D --> F
 F --> G[离线校准与Zarr]
 G --> H[条件Diffusion Policy]
```

西湖大学秦浩然等。两个对称半圆弹簧与三段波形梁提供离面刚度，PETG避免TPU滞后及PLA脆裂/蠕变，30N三方向静态FEA；刚性PLA接触面与磁体核心机械分离。五组三轴Hall磁力计、QT Py ESP32，单指宣称<35美元、5分钟组装、<1分钟换面；非完整系统成本。论文200Hz UDP磁信号插值至60Hz相机，ARKit 60Hz，外参对齐残差<2mm及<0.5°。两帧ResNet18 RGB、首帧差分后归一化磁向量和本体拼接条件1D U-Net diffusion；相对6DoF位姿+绝对夹爪宽度，滚动执行。

## 实验评测与对比

25N法向/剪切量程，训练SA、冻结测试SB，法向MAE .345→.705N(1.38→2.82%)、剪切 .196→.202N(.78→.81%)；多轴负载传感器只监督。Franka Research 3/Robotiq 2F-85，独立采集与部署指尖，同示范与训练预算。插头65示范，4/10→9/10；薯片63示范2/10→10/10；白板68示范3/10→9/10（坡度至15°）；仅首帧RGB+动态本体、触觉对照39示范0/10→9/10，非无视觉初始化。45秒上限，插入>80%长度、擦去>90%可见痕迹。

## 工程实践

固定实际仓0f8ce8f，MIT根许可；论文主页与Inception3D硬件指南分别提供。`guide/prints/*.3mf`、iOS 17+ Xcode/XcodeGen、桌面Python3.12 `printtac.py` 监控/上传/导出。实际ASKN v1 96字节小端：magic、sequence、mcu_time_us、5×(t,x,y,z)，左右UDP5557/5562、DHCP网关。iPhone独立保存MP4、pose.csv、magnetic_right/left.csv和manifest，离线export-zarr校准与对齐。`export_capture_to_zarr.py` 未检测aruco_gripper.csv时gripper width=0警告，必须审查有效宽度；动作取下一观察帧，非论文策略本身。

## 局限与风险

仅2力估计样本实例及每组10次任务，不能推断批量产线容差。长期疲劳、漂移、磁干扰及尺寸仍待验证。仓库含采集、硬件指南与打印件，但传感固件、力估计训练模型和策略训练/部署独立组件未见提供；未制造/实机验证。

## 结论

PETG双弹簧柔顺机构与5组三轴磁力计，单指低于35美元；跨实例力估计和无线手机示范支持四组接触任务。 以上均为作者报告或公开文件核对，无独立复现。

## 关联页面

- [触觉阻抗控制](../methods/tactile-impedance-control.md)：对照触觉反馈与明确阻抗闭环；论文策略非显式阻抗律。
- [模仿学习](../methods/imitation-learning.md)：核对数据监督、输入模态与实际下游验证。

## 参考来源

- [论文通读归档](../../sources/papers/printtac-arxiv-2612-39576.md)
- [官方代码与发布归档](../../sources/repos/printtac.md)

## 推荐继续阅读

- [原文](https://arxiv.org/pdf/2612.39576v1)与[官方源代码](https://github.com/Inception3D/PrintTac)对照。
