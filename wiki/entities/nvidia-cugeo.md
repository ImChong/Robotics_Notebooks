---
type: entity
entity_type: tool
project_id: nvidia-cugeo
code: https://github.com/NVIDIA/cugeo
project: https://nvidia.github.io/cugeo/
institutions: [nvidia]
tags: [nvidia, cuda, geospatial, gis, gpu]
status: complete
updated: 2026-12-10
summary: "NVIDIA 的单 GPU 平面空间 SQL、坐标转换与栅格处理库，开发者预览；不等于 PostgreSQL/PostGIS 服务或已部署的在轨系统。"
original:
  - ../../sources/repos/nvidia_cugeo.md
related:
  - ./nvidia-cuda.md
  - ../methods/robot-visual-perception.md
  - ../methods/visual-3d-reconstruction.md
  - ../overview/nvidia-physical-ai-toolchain-technology-map.md
---

# NVIDIA cuGeo：GPU 地理空间处理库 | NVIDIA cuGeo Geospatial Libraries

## 一句话定义

cuGeo 是 NVIDIA 的 GPU 地理空间开发者预览源码仓，包含处理平面矢量要素的 Geometry、转换坐标参考系的 Proj 与处理遥感影像的 Raster。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GIS | Geographic Information System | 组织、查询和处理带位置的数据 |
| CRS | Coordinate Reference System | 决定坐标轴、单位及参考框架 |
| EWKB | Extended Well-Known Binary | 示例执行路径的默认主机几何返回编码 |
| UTM | Universal Transverse Mercator | 以分带方式投影到平面，通常用米 |

## 为什么重要

空间连接、坐标投影和遥感瓦片处理常出现在机器人现场建图或仿真场景准备之前。能分开测数据读取、几何内核与回传，才知道 GPU 是否改善全链延迟。cuGeo 可作为 [机器人视觉感知](../methods/robot-visual-perception.md) 和 [视觉三维重建](../methods/visual-3d-reconstruction.md) 的上游准备环节，但不能代替这些算法。

## 核心原理

| 模块 | 输入与输出 | 约束 |
|---|---|---|
| Geometry | 具名表（如 GeoParquet、GeoJSON、声明几何列的 CSV）和空间 SQL → 表格及几何结果 | 单 GPU、平面几何与明确的 SQL 子集；先校对 CRS |
| Proj | 源/目标 CRS 与坐标数组 → 转换坐标，可取状态 | GPU/主机接口不混用；显式核查轴顺序与单位 |
| Raster | 支持的栅格影像 → 像素、重采样或正射结果 | 解码支持与设备路径取决于构建和输入 |

### 源码运行时序图：Geometry 本地文件 SQL、主机返回

静态核对 d0a34a0 的 [query_cli.rs](https://github.com/NVIDIA/cugeo/blob/d0a34a048af674127f75e24915722771f4b40e98/cugeo-geometry/crates/execution/src/query_cli.rs)。该入口默认使用本地设备索引 0，并请求 EWKB 主机输出；不是所有数据框/设备接口的统一时序。

```mermaid
sequenceDiagram
    participant Caller as 本地 SQL 调用方
    participant Query as execute_sql
    participant Plan as run_query
    participant Native as execute_bound_query_in_context
    Caller->>Query: SQL、文件目录与 NativeQueryBootstrap
    Query->>Plan: execute_query_configured 配置本地设备和 EWKB
    Plan->>Plan: 发现数据源、绑定、规划与设备接入检查
    Plan->>Native: 运行时、设备上下文和已绑定请求
    Native-->>Plan: 执行并交付分组结果
    Plan-->>Query: GroupedHostResult 或分阶段错误
    Query-->>Caller: 主机表结果或错误
```

## 工程实践

可从两个已对齐坐标的图层做空间连接，与同版本 CPU PostGIS 对照结果行数、边界相交和空几何，再分开记录 I/O、上传、计算和回传。不要把经纬度直接当米，也不要把 GPU 内核时间当完整数据流吞吐。预览阶段优先固定版本和样例，核对输入格式、NDV、CRS 与失败行为。

## 局限与风险

- PostGIS 风格不是 PostgreSQL 扩展、兼容全部 SQL 或等同地理经纬球面查询。参考库只用作结果对照。
- GeoNeMo 是调用多库的上层工具包，cuRF 是另一套雷达处理库。NVIDIA 和 SpaceX 公布的 Kyber Galaxy 是面向轨道数据中心的参考架构，不能据此认定 cuGeo、GeoNeMo 或 Kyber Galaxy 已经在轨商用。
- NVIDIA 对 Planet 分别描述 Pelican 上的 Jetson AGX Orin 与 Owl 的 Jetson Thor 计划；Esri 是合作工程，不能当作 ArcGIS 全面上线或 Kyber 运行证明。未执行源码构建、GPU 性能或在轨测试。

## 关联页面

- [NVIDIA CUDA](./nvidia-cuda.md) · [NVIDIA 物理 AI 工具链](../overview/nvidia-physical-ai-toolchain-technology-map.md)

## 参考来源

- [cuGeo 原文、源码与许可归档](../../sources/repos/nvidia_cugeo.md)

## 推荐继续阅读

- [Geometry 文档](https://nvidia.github.io/cugeo/geometry/index.html)：开始迁移前先核对 SQL 和运行边界。
- [GeoNeMo 官方介绍](https://blogs.nvidia.com/blog/geonemo-open-toolkit/)：区分加速库、上层工具和合作伙伴状态。
