# zhojyu/nedo 官方简化推理实现

- **固定代码版：** [d858433](https://github.com/zhojyu/nedo/tree/d8584335350e9171096d852378e55f47f60b82b8)，仓库 Apache-2.0；README 列出外部示例与上游数据来源，使用时另核对其条款。
- **入口：** [infer.py](https://github.com/zhojyu/nedo/blob/d8584335350e9171096d852378e55f47f60b82b8/infer.py) 读配置和检查点，构建布片或四面体场景，调用 solver，记录 rollout；另有 `render.py` 用于输出渲染。
- **已公开：** `checkpoints/2026-12-05.pt` 检查点，和两层服装、Franka、弹性体等示例配置。README 明确说这不是完整实现，不含训练和可配置历史等。
- **WebGPU：** [项目页](https://zhoujingyu.com/nedo/#interactive-webgpu-simulation) 提供浏览器交互版本，与 Python 推理入口分开。
- **验证范围：** 2026-12-07 静态核对权重文件、配置、求解器和演示入口；未执行 GPU 仿真、浏览器基准或训练。
