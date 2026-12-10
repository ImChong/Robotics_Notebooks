# CMU-Perceptual-Computing-Lab/openpose：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/CMU-Perceptual-Computing-Lab/openpose
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`CMakeLists.txt`、`.github/workflows/main.yml`、`scripts/CI/run_tests.sh`、`doc/00_index.md`、`doc/01_demo.md`、`doc/02_output.md`、`doc/03_python_api.md`、`doc/04_cpp_api.md` 与 `examples/openpose/openpose.cpp`（提交 `5c5d96523e`）。
- **通读：** 已完成
- **核对的提交：** `5c5d96523ef917bd30301245fdc8343937cae48d`
- **README：** https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/README.md
- **维护方短描述：** OpenPose: Real-time multi-person keypoint detection library for body, face, hands, and foot estimation
- **文档段落：** 入门指引、评测说明、引用信息
- **核对结论：** OpenPose（当前 CMake 版本 `1.7.0`）是面向多人实时全身关键点检测（躯干/足部最多 25 点、双手各 21 点、面部 70 点，共 135 点）的 C++ 核心库与 CLI/Python 工具链，支持图片、视频、摄像头、IP 相机及 FLIR 多目 3D 三角化重建。核心运行架构围绕 `op::Wrapper` 与 `op::Datum` 构建：CLI 入口 `examples/openpose/openpose.cpp` 通过 gflags 解析参数并依次调用 `WrapperStructPose`、`WrapperStructFace`、`WrapperStructHand`、`WrapperStructExtra`、`WrapperStructInput`、`WrapperStructOutput`、`WrapperStructGui` 完成线程流水线配置，再由 `opWrapper.exec()` 阻塞执行推理与 JSON/图像输出；Python API 则经由 Pybind11（`BUILD_PYTHON`）封装 `op::Wrapper` 与 `op::Datum`。项目采用 CMake 构建（支持 CUDA、OpenCL 与 CPU-only 后端，底层依赖 Caffe/OpenCV），`LICENSE` 明确为卡内基梅隆大学（CMU）**学术及非营利机构非商业研究专用协议**，任何商业用途须通过 FlintBox 另行获取授权。本次核对仅基于静态文档与源码读取，未执行本地编译或推理测试。
- [LICENSE](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/LICENSE)
- [CMakeLists.txt](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/CMakeLists.txt)
- [examples/openpose/openpose.cpp](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/examples/openpose/openpose.cpp)
- [doc/03_python_api.md](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/doc/03_python_api.md)
