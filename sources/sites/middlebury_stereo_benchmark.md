# Middlebury Stereo V3 官方评测协议与 SDK

- **原始链接：** [Eval3](https://vision.middlebury.edu/stereo/eval3/)
- **协议全文：** [V3 new features](https://vision.middlebury.edu/stereo/eval3/MiddEval3-newFeatures.html)；[数据与现行提交流程](https://vision.middlebury.edu/stereo/submit3/)。
- **SDK：** [作者 README 1.6](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3/README.txt)，[公开镜像固定提交源码对照](https://github.com/pengxutao/Middlebury/blob/9882560a2674d8264e7880002dc7c86ac56c095e/runevalF)，[C++ 入口](https://github.com/pengxutao/Middlebury/blob/9882560a2674d8264e7880002dc7c86ac56c095e/code/evaldisp.cpp)。镜像不是作者维护的仓库，未比对官方 ZIP 字节。
- **核对范围：** 2026-12-12 通读官方 V3 协议、现行下载/提交说明与 SDK README，静态对照镜像中的 `runevalF` → `evaldisp`；未跑评测或读取隐藏测试真值。
- **通读：** 已完成

Eval3 采用 15 对训练加 15 对测试；训练集公开左目视差和掩码。F/H/Q 都可作为统一的提交分辨率，但在线评分始终在 F 进行。默认 nonocc、bad2.0 衡量绝对误差大于 2 个全分辨率像素；另外区分 dense/sparse，展示覆盖和无效像素等指标。

## 对 wiki 的映射

- [Middlebury Stereo 节点](../../wiki/entities/middlebury-stereo-benchmark.md)
