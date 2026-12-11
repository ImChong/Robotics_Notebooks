---
type: entity
status: complete
project_id: repo-realsenseai-meta-intel-realsense
updated: '2026-12-10'
tags:
- repo
- github
summary: realsenseai/meta-intel-realsense 的独立仓库级详情；本站归类为机器人接口与驱动，记录其上游入口、可见文档及验证边界。
code: https://github.com/realsenseai/meta-intel-realsense
repository_owner: realsenseai
original:
- ../../sources/repos/repo-realsenseai-meta-intel-realsense.md
sources:
- ../../sources/repos/repo-realsenseai-meta-intel-realsense.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/robot-simulation-integration.md
---

# meta-intel-realsense 仓库详情 | realsenseai/meta-intel-realsense

## 一句话定义

`realsenseai/meta-intel-realsense` 是机器人接口与驱动导航下的独立项目。维护方在 GitHub 将其描述为：Yocto layer for realsense-sdk and librealsense

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| README | Read Me | 维护者给出的仓库用途与入口说明 |

## 为什么重要

按仓库身份归档，区分 `realsenseai/meta-intel-realsense` 的资料、依赖和发布范围与同主题的论文或分支。 上游将默认分支标为 `master`。

## 核心机制与资料入口

这是 Yocto 构建层，不是 RealSense 驱动或 ROS 节点本体。固定提交的层配置声明兼容 scarthgap，并依赖 openembedded-layer；镜像可选工具、示例和 Python 包。README 提醒其所述分支的 Python 包存在兼容问题，不把该提醒推广到全部分支。层的根许可与 librealsense 等第三方组件的许可要分别核对。未执行镜像构建或接相机。

### 构建流程

```mermaid
flowchart LR
  A["镜像配置登记构建层"]
  B["BitBake 解析配方"]
  C["选择库与工具"]
  D["打包镜像"]
  A --> B --> C --> D
```

## 工程实践

核对操作系统和 ROS 发行版、消息型别、TF 与硬件固件版本。

### 源码运行时序图

**不适用**：仓库 `realsenseai/meta-intel-realsense`（commit `67d11b1`）为 Yocto/BitBake 构建配方与内核补丁层，无独立可执行运行时主程序入口。

## 局限

这是以固定提交的官方技术文档和相关配置、实现为依据的详情，不是运行报告。未安装依赖、下载权重或做仿真、硬件验证；未核对许可条款时也不据此判断可商用。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/realsenseai/meta-intel-realsense)
- [核对的 README](https://github.com/realsenseai/meta-intel-realsense/blob/67d11b1aacb456ccf7cdfa1127b8fa6594cf7ab4/readme.md)
- [档案与版本信息](../../sources/repos/repo-realsenseai-meta-intel-realsense.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
