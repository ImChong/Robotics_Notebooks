---
type: entity
status: complete
project_id: repo-geographiclib-geographiclib
updated: '2026-12-10'
tags:
- repo
- github
summary: geographiclib/geographiclib 的独立仓库级详情；本站归类为工程工具与库，记录其上游入口、可见文档及验证边界。
code: https://github.com/geographiclib/geographiclib
repository_owner: geographiclib
original:
- ../../sources/repos/repo-geographiclib-geographiclib.md
sources:
- ../../sources/repos/repo-geographiclib-geographiclib.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/robot-simulation-integration.md
---

# geographiclib 仓库详情 | geographiclib/geographiclib

## 一句话定义

`geographiclib/geographiclib` 是工程工具与库导航下的独立项目。维护方在 GitHub 将其描述为：Main repository for GeographicLib

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| README | Read Me | 维护者给出的仓库用途与入口说明 |

## 为什么重要

按仓库身份归档，区分 `geographiclib/geographiclib` 的资料、依赖和发布范围与同主题的论文或分支。 上游将默认分支标为 `main`。

## 核心机制与资料入口

GeographicLib 的测地线正解从起点、方位和距离求终点；反解从两端坐标求距离。机器人定位常用的 LocalCartesian 是另一套接口：以给定经纬度和椭球高建立原点，将观测转到地心直角坐标，减去原点再旋转到本地东、北、天坐标。经纬度输入为度，椭球高和位置输出为米；不是海拔，也不等于 NED。核对的是 C++ 库接口与官方示例，不代表验证了任一定位算法精度。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant App as 调用方
    participant Local as LocalCartesian
    participant Earth as Geocentric
    App->>Local: 传入原点经纬度和椭球高
    Local->>Earth: 计算原点地心坐标
    Local->>Local: 保存原点和局部旋转
    App->>Local: Forward 传入观测经纬高
    Local->>Earth: 转换观测为地心坐标
    Local->>Local: 减去原点并旋转
    Local-->>App: 返回局部东、北、天坐标
```

## 工程实践

按工程依赖选版本、平台和输入输出；工具可安装不代表对目标机器人即插即用。

## 局限

本页基于固定版本的上游资料；文档核对不是运行验证。未安装依赖、下载权重或做仿真、硬件验证；未核对许可条款时也不据此判断可商用。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/geographiclib/geographiclib)
- [核对的 README](https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/README.md)
- [档案与版本信息](../../sources/repos/repo-geographiclib-geographiclib.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
