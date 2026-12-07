# 4K4World 官方推理代码、权重与演示

- **项目主页：** <https://weiyixue999.github.io/4K4World.github.io/>
- **仓库：** <https://github.com/weiyixue999/4K4World>
- **核对提交：** [5ae653ca08d6b80abd1c52471e689e86fdcb83f0](https://github.com/weiyixue999/4K4World/tree/5ae653ca08d6b80abd1c52471e689e86fdcb83f0)
- **权重：** [WEIYIXUE/4K4World](https://huggingface.co/WEIYIXUE/4K4World)，公开文件清单与仓库的模块清单核对；未下载校验权重内容。
- **在线演示：** [Hugging Face Space](https://huggingface.co/spaces/WEIYIXUE/4K4World)，核对公开状态、运行元数据和 Gradio 源码，未上传图片或运行 GPU 推理。
- **开源边界：** 原创推理代码按仓库 LICENSE 及 README 为 CC BY-NC 4.0，原创重建权重按 WEIGHTS_LICENSE 为 MIT；第三方另有许可（如 Pi3X 权重仍为 CC BY-NC 4.0）。仓库未发布完整分阶段训练代码。
- **收录页：** [4K4World](../../wiki/entities/paper-4k4world.md)

## 核验的运行入口

- infer.py 支持已标定 scene.json 与未标定照片；默认 COLMAP，注册不能完整覆盖输入时走 DA3。默认深度后端 UniMatch，默认 three-base 扩大覆盖、细化 0 次，不能据此直接复现论文单参考视锥两次细化的数值。
- run 读取配置、建数据集和引擎，保存 gaussians.ply，可另输出插值与螺旋视频。已标定输入使用 OpenCV camera-to-world 位姿，内参按各原图像素填写。
- Space 接受重叠静态场景照片或从视频取帧，而不是文本提示。Space 预览／下载 PLY 去掉高阶球谐系数，螺旋视频则保留完整三阶球谐的渲染。
