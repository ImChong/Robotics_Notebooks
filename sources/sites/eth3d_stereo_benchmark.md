# ETH3D Low-res Two-View Benchmark 官方协议与参考源码

- **原始链接：** <https://www.eth3d.net/low_res_two_view>
- **数据集：** [官方 Low-res two-view 下载与划分](https://www.eth3d.net/datasets#low-res-two-view)。
- **评测文档：** [官方数据格式、提交与评测](https://www.eth3d.net/documentation)；核对 two-view 专属小节。
- **官方评测实现：** [ETH3D/two-view-evaluation](https://github.com/ETH3D/two-view-evaluation/blob/42af334d3e839687d69b442da2624b608efda031/src/main.cc)，固定提交 `42af334d3e839687d69b442da2624b608efda031`；[许可文本](https://github.com/ETH3D/two-view-evaluation/blob/42af334d3e839687d69b442da2624b608efda031/LICENSE.txt)。
- **核对范围：** 2026-12-12 通读官方现行两视图协议正文和该轨数据段、评测器 README、CMake 目标、入口及指标计算分支；不读动态榜单每一行，未编译或提交。
- **通读：** 已完成

Low-res Two-View 与高分辨率多视图是分立的测试轨。训练真值使用左目 PFM；无 GT 用无穷值标示。官方代码按掩码排除无 GT 或被 mask 排除的像素；无效预测排除在误差统计之外，并让覆盖率下降。阈值比较使用严格大于；应同时报掩码和预测覆盖率。

## 对 wiki 的映射

- [ETH3D 节点](../../wiki/entities/eth3d-stereo-benchmark.md)
