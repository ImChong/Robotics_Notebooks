# Gamma-Robot/ECHO_deploy：Unitree G1 部署

- 地址：https://github.com/Gamma-Robot/ECHO_deploy
- 固定提交：0e64c01cd11daac1a3295f216bb62e2a1aa95bf1
- 核查日期：2026-12-29
- 许可证：MIT；第三方组件保留原许可。
- 通读：README、核心控制入口、策略、观测、配置、DDS bridge、权重元数据与 LFS 指针；59 个 Python 文件 AST 通过。

同一 Python 50 Hz controller 支持 MuJoCo 500 Hz / 10 与 DDS 桥配置 1000 Hz / 20；默认 timer 发状态，UDP 新命令触发 DDS 发布。Pico / Xsens / 录制动作回放。CPU ONNX Runtime，PRE 8199→29，CRA-NDR 六个输入共104085元素，输出 29 动作、64 latent 和 29 prior_action。PRE LFS 99,846,300 B，CRA-NDR 113,237,552 B，未实际下载模型。未见 ECHO-H ONNX。源码测试 test_cra_memory 五项 NumPy 通过（MuJoCo 依赖缺失，仅 mock import，不调用仿真）。未做机器人执行或时延基准。

- [ECHO 详情](../../wiki/entities/paper-echo-bfm.md)
