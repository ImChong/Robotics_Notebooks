# AIDajiangtang/Superpoint-LightGlue-Image-Stiching：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `3eca3a52643bc74352fee18dc9f07ec16ab213a9` 下的 `README.md`、`README_EN.md`、`CMakeLists.txt`、`cppDemo.cpp`、`superpoint.cpp`、`lightglue.cpp`、`Pretrained Models/Readme.md` 与 `Thirdparty/README.md`。
- **通读：** 已完成
- **核对的提交：** `3eca3a52643bc74352fee18dc9f07ec16ab213a9`
- **README：** https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/README.md
- **维护方短描述：** OpenCV图像拼接Pipeline集成 SuperPoint 、LightGlue 特征点检测和匹配深度学习模型
- **核对结论：** 该仓库通过继承 OpenCV 4.5.5 拼接管线的特征提取基类（`Feature2D`）与特征匹配基类（`FeaturesMatcher`），分别实现 `SuperPoint` 与 `LightGlue` 两个 C++ 类，并借助 ONNX Runtime（1.15.1）加载 `.onnx` 预训练模型完成推理后接入 `cv::Stitcher`。构建配置 `CMakeLists.txt` 编译动态库 `feature_matcher` 与可执行示例 `cppDemo`，在 Windows 11 + Visual Studio 2019 环境下测试，同时仓库内提供了 C# 示例（`csharpDemo.cs`）、分卷压缩的 ONNX 模型与第三方 Win-x64 依赖说明。仓库未包含 LICENSE 文件，未声明开源许可条款。

## 已核对的关键文件

- [CMakeLists.txt](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/CMakeLists.txt)
- [cppDemo.cpp](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/cppDemo.cpp)
- [superpoint.cpp](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/superpoint.cpp)
- [lightglue.cpp](https://github.com/AIDajiangtang/Superpoint-LightGlue-Image-Stiching/blob/3eca3a52643bc74352fee18dc9f07ec16ab213a9/lightglue.cpp)
