# PanoExchange 官方代码
- **类型：** repo
- **代码：** https://github.com/sunboy0617/PanoExchange
- **版本：** f854addc8b4efab57fb55851a4f2dc65f32f0fdd
- **核对范围：** README、docs/inputs.md、scripts/inference/demo_2agent.sh、run.sh、demo.py、panoexchange/pipelines/infer.py、engines.py 关键运行路径、data/case.py、stage2/multiagent.py；55个Python AST，三个公开例子输入验证。其他辅助代码未逐行读，未执行GPU生成。
- **通读：** 未完成

已公开推理与数据预处理、数据集；训练代码/配置和完整训练权重尚未公开，README称未来两周补齐（计划而非保证）。根目录未见LICENSE，数据集 Apache-2.0 元数据不代表代码许可。Linux Python3.10、PyTorch2.6 CUDA12.4、H20-3e 测试环境。

demo_2agent.sh→demo.py→panoexchange.pipelines.infer (load_case)→projection→stage1→encode→geometry→stage2→输出mp4。projection平均一致可见表面丢弃冲突，DA3推理深度，stage1补全并合成已知像素；encode只用初帧和描述，geometry构建DA3网格对应；stage2联合去噪和VAE解码。推理要求显式提供全景相机轨迹与原生坐标系转换，不自动求平均位姿；阶段缓存校验依赖和指纹；入口要求完整stage2 checkpoint（即使选择stage1路径）。三例 `python demo.py --example carla_night/carla_3agent/carla_4agent --check-inputs`（分别运行）均 valid=true，2/3/4 agents, frames77, uses_future_rgb=false；此为基础输入校验，不证明几何正确或推理通过。
