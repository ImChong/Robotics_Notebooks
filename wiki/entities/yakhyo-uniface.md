---
type: entity
project_id: yakhyo-uniface
project: https://yakhyo.github.io/uniface/
code: https://github.com/yakhyo/uniface
repository_owner: yakhyo
tags: [repo, computer-vision, face-analysis, onnx]
status: complete
updated: 2026-12-16
original:
  - ../../sources/repos/yakhyo-uniface.md
sources:
  - ../../sources/repos/yakhyo-uniface.md
related:
  - ../methods/robot-visual-perception.md
  - ../methods/object-detection.md
summary: "UniFace 用统一的数据结构组合 Python 人脸分析组件；高级分析入口与独立的追踪、网格、分割等模块应分开选择。"
---

# UniFace：统一的 Python 人脸分析库 | Unified Face Analysis Library for Python

## 一句话定义

UniFace 整理检测、对齐、识别、追踪、关键点、人脸网格和解析等组件。统一的是库的接口与结果对象，不是用同一个模型解决全部任务。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| ONNX | Open Neural Network Exchange | 模型交换格式，配合 ONNX Runtime 执行 |
| CUDA | Compute Unified Device Architecture | NVIDIA GPU 后端所需的软件栈 |
| BGR | Blue, Green, Red | 源码中的图像通道顺序 |

## 为什么重要

机器人视觉应用可以复用检测结果，而不用给每项分析任务各接一套图像管线。但检测框、关键点、面部网格、分割和活体分数是不同输出；需要按用途分别验收。

## 核心机制

作者功能表列出 15 类任务。当前 `FaceAnalyzer.analyze` 先检测，按配置提取特征，再遍历显式注册的逐脸预测器；追踪、Face Mesh 和解析等也在库里，但不能把功能表当作一次调用的默认输出。Face Mesh 标称支持 468/478 个三维点、解析表列 19 类模型；网格坐标不能直接当成相机标定后的米制深度。

```mermaid
flowchart LR
    A["图像"] --> B["检测人脸"]
    B --> C["可选分析和扩展预测器"]
    C --> D["返回 Face 结果"]
    B --> E["按任务单独选用追踪、网格或解析组件"]
```

## 工程实践

CPU 和 Apple Silicon 按作者文档使用 CPU 安装选项，CUDA 用 GPU 选项。源码按运行时实际可用项排序 CoreML、CUDA、CPU；安装选项不保证硬件加速，部署时要检查实际选用的后端。模型首次使用可能下载权重，应单独确认来源、许可和离线缓存。对于只需几何的应用，不应默认保留身份特征。

```mermaid
sequenceDiagram
    participant U as 调用方
    participant A as FaceAnalyzer
    participant D as Detector
    participant P as 已配置的逐脸模块
    U->>A: analyze 传入 BGR 图像
    A->>D: detect
    D-->>A: 人脸列表
    loop 每张人脸
        A->>P: 可选特征与显式注册的预测
        P-->>A: 更新结果或记录失败
    end
    A-->>U: 返回 Face 列表，部分字段可能为空
```

## 局限

MIT 是库源码许可，预训练权重不一定可商用。活体模型得分不是身份或安全保证；涉及人脸数据应限定用途、同意和留存。未安装或独立测试准确率、延迟及生产适用性。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md)：明确视觉输出字段、后端与部署验证。
- [目标检测](../methods/object-detection.md)：检测框是后续分析的输入，不等同身份或分割结果。

## 参考来源

- [作者仓库](https://github.com/yakhyo/uniface) · [安装与模型文档](https://yakhyo.github.io/uniface/) · [PyPI](https://pypi.org/project/uniface/) · [固定源码归档](../../sources/repos/yakhyo-uniface.md)

## 推荐继续阅读

先查接口实际返回字段，再查所选模型的输入、支持后端、权重许可与评测条件。
