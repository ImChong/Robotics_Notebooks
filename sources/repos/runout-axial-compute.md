# runout v0.1.0：Axial Compute 官方代码与发布

- **仓库：** [Axial-Compute/runout](https://github.com/Axial-Compute/runout)
- **原文：** [固定提交 bc1fa5e](https://github.com/Axial-Compute/runout/tree/bc1fa5e0d919429add1164e8ed535d0f01096407) · [v0.1.0 发布](https://github.com/Axial-Compute/runout/releases/tag/v0.1.0)（2026-12-03）
- **维护方／许可：** Axial Compute，Apache-2.0。
- **核对范围：** 2026-12-04 核对 README、CHANGELOG、pyproject、CLI、距离查询、MuJoCo 适配的接口及后端边界；未逐行审计全部内核。
- **通读：** 已完成
- **实测：** 从上述提交运行 `python -m runout doctor --device numpy --json`，FP64 自检通过。两个相距 3 mm 的平行 OBJ 三角形，`pair --device numpy --no-volume` 输出距离上下界均为 3 mm；默认通过，要求间隙 4 mm 时正确返回退出码 1。未运行 CUDA、Warp CPU、布尔体积、STEP 转换、MuJoCo Warp 或实物。
- **映射：** [runout](../../wiki/entities/runout-axial-compute.md)
