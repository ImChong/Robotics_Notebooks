# NVIDIA cuGeo：GPU 地理空间处理库 | NVIDIA cuGeo Geospatial Libraries

- **原文：** <https://github.com/NVIDIA/cugeo>
- **文档：** <https://nvidia.github.io/cugeo/>
- **版本：** v0.1 开发者预览，核对 [d0a34a0](https://github.com/NVIDIA/cugeo/tree/d0a34a048af674127f75e24915722771f4b40e98)。
- **核对范围：** 官方仓库 README、发布和许可证说明、Geometry/Proj/Raster 入口与 Geometry 的查询 API、执行入口、官方安装与接口边界；同时核对 GeoNeMo 技术说明与 Kyber Galaxy 公告。源码为选择性静态追踪，不是编译或 GPU 实测。
- **通读：** 已完成
- **许可：** 原创源码、文档和测试材料为 Apache-2.0；第三方数据和依赖按 [LICENSING.md](https://github.com/NVIDIA/cugeo/blob/d0a34a048af674127f75e24915722771f4b40e98/LICENSING.md) 各自授权。v0.1 交付源码，不代表提供稳定 ABI、预编译发行包或可直接上星的成品。

## 原文定位

- [Geometry](https://nvidia.github.io/cugeo/geometry/index.html)：以 PostgreSQL 18.6 / PostGIS 3.6.4 为对照，覆盖单 GPU 平面几何子集；不启动 PostgreSQL/PostGIS 服务，无法执行的查询拒绝。
- [Geometry 安装](https://nvidia.github.io/cugeo/geometry/guide/how-to/install-geometry-for-the-interface-you-use.html)：按接口选择 Linux 环境；官方预览安装要求含 glibc 2.38+ 和支持 CUDA 13 的驱动，不应只凭 GPU 型号判断。
- [Proj](https://nvidia.github.io/cugeo/proj/index.html)：坐标参考系变换，API 区分 NumPy 主机与 CuPy 设备数组。
- [Raster](https://nvidia.github.io/cugeo/raster/index.html)：栅格读写与处理，覆盖 GeoTIFF、JPEG 2000、正射校正等；GPU 路径需确认相应编译选项、库与格式条件。
- [GeoNeMo 官方介绍](https://blogs.nvidia.com/blog/geonemo-open-toolkit/) · [技术博客](https://developer.nvidia.com/blog/nvidia-space-computing-platform-expands-computing-in-orbit-and-accelerates-geospatial-agents/) · [Kyber Galaxy 发布公告](https://nvidianews.nvidia.com/news/nvidia-launches-vera-rubin-nvl72-space-computing-platform-in-partnership-with-spacex)：2026-12-01 GTC Washington, D.C. 平台发布。GeoNeMo 是上层工具包，cuGeo/cuRF 分别是地理空间和雷达处理库；和 SpaceX 联合设计的 Kyber Galaxy 是轨道算力参考架构，不是 cuGeo 已在其上生产运行的证据。

**对 wiki 的映射：** [NVIDIA cuGeo](../../wiki/entities/nvidia-cugeo.md)。
