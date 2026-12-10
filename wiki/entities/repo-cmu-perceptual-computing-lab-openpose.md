---
type: entity
status: complete
project_id: repo-cmu-perceptual-computing-lab-openpose
updated: '2026-12-10'
tags:
- repo
- github
summary: CMU-Perceptual-Computing-Lab/openpose 的独立仓库级详情；梳理 OpenPose 135 点全身关键点检测架构、op::Wrapper 流水线、CMake/Pybind11 构建及非商业许可边界。
code: https://github.com/CMU-Perceptual-Computing-Lab/openpose
repository_owner: CMU-Perceptual-Computing-Lab
original:
- ../../sources/repos/repo-cmu-perceptual-computing-lab-openpose.md
sources:
- ../../sources/repos/repo-cmu-perceptual-computing-lab-openpose.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# openpose 仓库详情 | CMU-Perceptual-Computing-Lab/openpose

## 一句话定义

`CMU-Perceptual-Computing-Lab/openpose` 是首个在单张图像上实现多人实时人体躯干、足部、手部与面部联合关键点检测（最多 135 个关键点）的 C++/Python 视觉库。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PAF | Part Affinity Fields | 部位亲和场，用于多人自底向上（bottom-up）关键点关联，使躯干检测耗时基本不随人数增加 |
| BODY_25 | 25-Keypoint Body/Foot Model | OpenPose 默认 25 点人体+足部骨架输出格式（另有 COCO 18 点与 MPI 15 点格式） |
| FLIR | FLIR / Point Grey Camera | 仓库内置 3D 同步模块原生支持的多视角工业相机接口 |
| GUI | Graphical User Interface | 可视化显示界面，可通过 `--display 0` 或 `--no_display` 关闭以做无头批处理 |

## 为什么重要

在人机协作、动作捕捉与遥操作示教数据采集等机器人场景中，OpenPose 提供了端到端的全身关键点（BODY_25 躯干足部 + 2×21 手部 + 70 面部关键点）以及多相机标定与 3D 三角化重建流水线；其核心 `op::Wrapper` 多线程流水线与 JSON/数组输出格式成为大量后续姿态估计与行为分析系统的工程基线。

## 核心机制与资料入口

仓库默认分支为 `master`（CMake 工程版本 `1.7.0`），核心代码与接口组织如下：

1. **多模块检测与重建能力**：
   - **2D 多人关键点**：基于 Part Affinity Fields（PAFs）执行躯干/足部检测，运行耗时基本不随画面人数增长；手部（2×21 点）与面部（70 点）检测以人体框为先验逐人推理（因此手/面耗时随人数线性增加），亦可配置独立检测器输入。
   - **3D 与标定工具箱**：`include/openpose/3d/` 与 `doc/advanced/` 提供多相机内外参/畸变标定及 3D 关键点三角化重建模块，支持单人跟踪平滑。
2. **核心运行时架构（`op::Wrapper` + `op::Datum`）**：
   - `examples/openpose/openpose.cpp` 是官方 CLI 示例主入口（编译产出 `openpose.bin` 或 `OpenPoseDemo.exe`）。程序先用 `gflags` 解析命令行标志，在 `configureWrapper` 中按需装配 `WrapperStructPose`、`WrapperStructFace`、`WrapperStructHand`、`WrapperStructExtra`、`WrapperStructInput`、`WrapperStructOutput` 与 `WrapperStructGui`，随后调用 `opWrapper.exec()` 启动内部多线程流水线（或通过 `disableMultiThreading()` 切换单线程）。
   - 结果通过 `op::Datum` 在线程间传递，支持保存 `--write_json`（每帧输出 `people` 数组，包含 `pose_keypoints_2d`、`face_keypoints_2d`、`hand_left_keypoints_2d`、`hand_right_keypoints_2d` 及 3D 字段）以及渲染图像/视频或 UDP 转发。
3. **跨平台构建与 Python API**：
   - 顶层 `CMakeLists.txt` 支持 Linux、macOS 与 Windows，支持 CUDA（NVIDIA GPU）、OpenCL（AMD GPU）与 `CPU_ONLY` 三类计算后端。
   - `doc/03_python_api.md` 说明开启 `-DBUILD_PYTHON=ON` 后，通过 Pybind11 将 `op::Wrapper`、`op::Datum`、`op::Array<float>` 与 `cv::Mat` 映射为 Python 对象和 NumPy 数组。

### 构建与使用流程

```mermaid
flowchart LR
    A["CMake 配置 (CUDA / OpenCL / CPU_ONLY, BUILD_PYTHON)"] --> B["编译核心库与示例 (openpose.bin / pyopenpose)"]
    B --> C["准备输入源 (image_dir / video / webcam / FLIR)"]
    C --> D["op::Wrapper 流水线推理 (Pose / Face / Hand / 3D)"]
    D --> E["输出渲染图、JSON 关键点或 NumPy 数组"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "main() (examples/openpose/openpose.cpp)"
    participant GFlags as "gflags::ParseCommandLineFlags"
    participant Demo as "openPoseDemo() / configureWrapper()"
    participant Wrapper as "op::Wrapper (opWrapper)"
    participant Pipeline as "Pose/Face/Hand & Output Workers"

    CLI->>GFlags: 解析 --image_dir / --video / --face / --hand / --write_json
    CLI->>Demo: 调用 openPoseDemo()
    Demo->>Wrapper: configure(WrapperStructPose / Face / Hand / Extra)
    Demo->>Wrapper: configure(WrapperStructInput / Output / Gui)
    Demo->>Wrapper: opWrapper.exec() 启动并阻塞等待流水线
    loop 每帧 op::Datum
        Wrapper->>Pipeline: Producer 读取帧并送入 Pose PAF 推理
        Pipeline->>Pipeline: 可选 Face/Hand 关键点与 3D 三角化
        Pipeline-->>Wrapper: 写入 JSON / 渲染图像 / GUI 显示
    end
    Wrapper-->>Demo: 流水线结束并打印总耗时
```

> 图依据：`examples/openpose/openpose.cpp`、`doc/01_demo.md`、`doc/02_output.md` 与 `doc/03_python_api.md` 源码与文档。

## 工程实践

- **无头与内存控制**：CI 脚本 `scripts/CI/run_tests.sh` 演示了无头批处理典型参数组合：通过 `--display 0`（或 `--no_display`）关闭 GUI，结合 `--net_resolution -1x32` 降低网络分辨率、通过 `--write_json` 与 `--write_images` 导出结构化关键点，可在低显存或无显示环境下运行。
- **自定义扩展方式**：C++ 二次开发可参考 `doc/04_cpp_api.md`，将 `examples/tutorial_api_cpp/` 示例复制至 `examples/user_code/` 并在 `CMakeLists.txt` 注册即可参与全工程编译；Python 端亦可通过 `op::Datum` 插入自定义前后处理。

## 局限

本文档是对上游提交 `5c5d96523e` 的静态源码与文档核对，并非本地编译或推理基准测试报告。特别需注意许可边界：仓库根目录 `LICENSE` 为卡内基梅隆大学（CMU）**学术或非营利机构非商业研究专用软件许可**，明确禁止商业用途及未授权衍生分发，商业场景须按 README 指引通过 FlintBox 联系授权。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/CMU-Perceptual-Computing-Lab/openpose)
- [核对的 README](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/README.md)
- [非商业研究许可 LICENSE](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/LICENSE)
- [CLI Demo 源码 openpose.cpp](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/examples/openpose/openpose.cpp)
- [顶层构建文件 CMakeLists.txt](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/5c5d96523ef917bd30301245fdc8343937cae48d/CMakeLists.txt)
- [档案与版本信息](../../sources/repos/repo-cmu-perceptual-computing-lab-openpose.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
