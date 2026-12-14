---
type: entity
project_id: leejy2006-plumb
project: https://github.com/leejy2006/plumb
code: https://github.com/leejy2006/plumb
tags: [robot-learning, data-tooling, data-quality, teleoperation]
status: complete
updated: 2026-12-14
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/robot-sensor-integration.md
sources:
  - ../../sources/repos/leejy2006-plumb.md
original:
  - ../../sources/repos/leejy2006-plumb.md
summary: "Plumb 是用 Python 标准库实现的机器人采集包交付验收 CLI；检查视频容器、时间戳、标定和清单，不判断任务是否做成。"
---

# Plumb: Robot Capture Data Acceptance · 机器人采集包交付验收

## 一句话定义

用 Python 标准库检查第一视角、手持示教和遥操作数据是否符合预设的交付格式。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| CLI | Command-Line Interface | 从命令行批量检查目录 |
| IMU | Inertial Measurement Unit | 采样率和时间序列检查对象 |
| CI | Continuous Integration | 可通过退出状态接入交付门禁 |

## 为什么重要

采集包能打开不代表能用于训练。通道、时间戳、标定缺失应在交付时发现，而不是训练出问题后倒查。

## 核心原理

脚本从 MP4 容器读帧数和时长，对照时间戳表，并用拟合残差与帧间隔分布提示量化或重采样。其余规则覆盖 IMU、位姿、深度、手部数据、标定、元数据与 manifest 哈希。源码假定四路相机的目录约定，迁移时应逐项核对。

```mermaid
flowchart LR
    A["采集包"] --> B["容器和时间戳"]
    A --> C["传感器、标定和清单"]
    B --> D["按预设协议分级"]
    C --> D
    D --> E["验收与复核"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as plumb.py main
    participant P as check
    participant F as 采集包文件
    participant R as render
    C->>P: 逐有效目录发起检查
    P->>F: 读取容器、时间戳和哈希
    P-->>C: 返回分级结果
    C->>R: 格式化报告
    C->>F: 尝试写入 plumb_report.md
    C-->>C: 根据是否有 FAIL 设置退出码
```

按[固定源码](https://github.com/leejy2006/plumb/blob/719d5f80a3de2ae044c68043a093c3787723660e/plumb.py)静态核对，未用用户数据试跑。

## 工程实践

`python plumb.py check <目录>` 查到 FAIL 返回 1，无有效目录等用法问题返回 2；WARN／SKIP 不会单独令退出码非零。脚本尝试写回包目录，报告写入异常不会中断验收。在可写副本中运行、单独留存标准输出，再复核 WARN/SKIP。

## 局限

帧数、时长和清单哈希不等于跨相机视频去重；代码不会逐帧比较两路画面。标定文件存在也不代表标定准确。验证文档提到的 233 条轨迹对账使用动作及子任务指标，不能宣传为公开 CLI 的准确率。进一步质量验收仍应按任务抽查回放。

## 关联页面

- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
- [机器人传感器集成](../methods/robot-sensor-integration.md)

## 推荐继续阅读

- [官方仓库](https://github.com/leejy2006/plumb)
- [作者验证报告](https://github.com/leejy2006/plumb/blob/719d5f80a3de2ae044c68043a093c3787723660e/docs/validation.md)：区分外部对账与 CLI 自身的规则检查。

## 参考来源

- [官方仓库与固定提交归档](../../sources/repos/leejy2006-plumb.md)
