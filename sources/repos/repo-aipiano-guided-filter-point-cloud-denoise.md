# aipiano/guided-filter-point-cloud-denoise：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/aipiano/guided-filter-point-cloud-denoise
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`main.py` 及仓库目录树（提交 `ea31eeb905d261712c52f91a7411737b2cfea6ea`）。
- **通读：** 已完成
- **核对的提交：** `ea31eeb905d261712c52f91a7411737b2cfea6ea`
- **README：** https://github.com/aipiano/guided-filter-point-cloud-denoise/blob/ea31eeb905d261712c52f91a7411737b2cfea6ea/README.md
- **维护方短描述：** Use guided filter to reduce the noise of a 3d point cloud.
- **文档段落：** 3D 引导滤波公式图、去噪示例、参考文献
- **核对结论：** 该仓库是一个轻量级单脚本教学/原型实现，用 NumPy 与 Open3D 将 2D 引导图像滤波推广至 3D 点云去噪。`main.py` 读取 `data/bun_zipper.ply` 后注入高斯噪声，通过 `KDTreeFlann` 半径邻域搜索构造局部均值与 3x3 协方差矩阵，计算线性变换系数 `A = cov @ inv(cov + epsilon * I)` 与 `b = mean - A @ mean` 并连续两次迭代更新点坐标后可视化。仓库未声明开源许可证（`license: None`）及依赖清单，且使用早期 Open3D 顶层 API（如 `o3d.read_point_cloud`、`o3d.KDTreeFlann`）。
- [README.md](https://github.com/aipiano/guided-filter-point-cloud-denoise/blob/ea31eeb905d261712c52f91a7411737b2cfea6ea/README.md)
- [main.py](https://github.com/aipiano/guided-filter-point-cloud-denoise/blob/ea31eeb905d261712c52f91a7411737b2cfea6ea/main.py)
