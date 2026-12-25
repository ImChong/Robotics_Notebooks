# Raiden / Raiden-Sim 官方源码与发布核读

- Raiden 固定提交：[a505e953](https://github.com/TRI-ML/raiden/tree/a505e953c1cc7cf6d2ef57257ffa7336832aa48d)
- Raiden-Sim 固定提交：[07f9be16](https://github.com/TRI-ML/raiden-sim/tree/07f9be16cc6e1dc1b325002f7eb8b5718d6049f9)
- [论文归档](../papers/raiden_arxiv_2612_36361.md) · [项目](https://raiden.tri.global/) · [文档](https://tri-ml.github.io/raiden/)；两仓库 LICENSE 明确 CC BY-NC 4.0，不允许商业使用；第三方依赖/对象各有许可。
- **通读：** 已完成
- 范围：README、LICENSE、录制及复现文档，raiden/entry.py、cli.py、recorder.py、server.py、hardware/backend.py、dataset/convert.py；raiden_sim/backend.py、cli.py、assets.py、policy/episode.py、policy/executor.py、docs/guide/policies.md。核心路径/函数静态核对，不代表所有代码运行或硬件验证。
## 实际入口
rd main 先 split_backend_args、load_backend、activate，之后导入 cli.main；硬件接口 make_arm/make_camera/make_tactile 与 config_dir/provenance。SimBackend 构建任务世界、physics/renderer，把模拟 arm/camera 交回同一控制与录制链，真机 leaders 可继续操纵 sim；--sim 路径 wall-clock，专用政策评测 per-task Episode.run 以锁步推进，不能混为同一执行时钟。
DemonstrationRecorder.start_recording → camera_loop / robot_loop → stop_recording → robot_data.npz 与 metadata.json，配置和校准复制；DaggerRecorder 使用现有 inference loop 的 camera handles 和每帧控制者标记。RaidenPolicyServer 提供 chiral WebSocket，camera/proprio threads，_make_obs 计算右腕180°修正与当前关节FK外参；不保证硬实时安全。
convert_recording：参考 ego camera slot，其他帧最近匹配≤半帧16.7ms 且不重复使用；落在关节日志外或缺相机帧的 slot 丢弃；实测关节插值、命令取前值，动态腕外参按各相机时刻FK，统一左臂基座坐标。成功默认转换，可选 include_failures。LeRobot v3默认、v2.1可选，视频 / 标定 / 关节 / EE / provenance / HG-DAgger 信息。
Sim 专用 raiden-sim policy --model pi05/foundry/flexpi/cosmos3 --server --task --ic ...；外部 GPU server 必须另启。Episode.run 从 IC和校准初始状态构建世界，渲染并经客户端请求计划，Executor.step 30Hz 使用 14D绝对关节命令；dense 模式按捕获tick对齐融合、chunk stop/go；限制初始15tick ramp、跳变 e-stop 及模型特定限幅；输出各相机 mp4 与 JSON trace。公开政策 CLI 列四个已训练模型，不包含 ASPIRE 入口；原论文的特权 rubric 自动 scorer 在上述代码路径未确认完整可复现。Flex-pi depth 要额外 ONNX Runtime / TRI Stereo LFS 权重；默认 Cycles 需 gsplat/CUDA；无真实模型的 --sim teleop 并非定量评测。
## 发布核验
- 项目页 HTML 实际可访问，标题 Raiden 2.0；Sim distillation 明示 Coming soon，不能声称额外合成训练集已发布；动态视频/3D 未独立交互。
- [1800示范](https://huggingface.co/datasets/TRI-ML/raiden-multitask-teleop) HF API公开 ungated，CC BY-NC 4.0；数据卡是三双目 stream，而原始采集四 camera，不能把已发布三视角当四视角。
- [真实评测](https://huggingface.co/datasets/TRI-ML/raiden-multitask-eval-rollouts) 2327 条四策略 real rollout（论文3150含ASPIRE，非全部），公开 ungated；[模拟评测](https://huggingface.co/datasets/TRI-ML/raiden-multitask-eval-rollouts-sim) 3150，gated:auto（需要同意条款），未下载门控数据。
- [资产](https://huggingface.co/datasets/TRI-ML/raiden-sim-assets)：公开 ungated，代码 REVISION=v0.8.2，MANIFEST_SHA256=d1d55b770a348d216632a49993b92cd0fa12610ea19b68488cd16257a109495b；每任务下载需要的对象、机器人、站点和 IC，逐文件校验。MuJoCo 4.0.0固定；墙钟 teleop 非确定性，Cycles 跨 GPU 有差异，文档报告 wrist FK 最大约3.7mm。
- 四模型 HF API 均公开模型列表：[pi05](https://huggingface.co/TRI-ML/pi05-raiden-multitask)、[Foundry](https://huggingface.co/TRI-ML/foundry-raiden-multitask)、[FlexPi](https://huggingface.co/TRI-ML/flexpi-raiden-multitask)、[Cosmos3](https://huggingface.co/TRI-ML/cosmos3-raiden-multitask)，标注 CC BY-NC 4.0。四个模型均 ungated，API 文件树明确列 pi05 checkpoint/185532、Foundry 89999、FlexPi 169490、Cosmos3 90560；未下载和执行。资产 v0.8.2 manifest 实际下载 SHA-256 与代码固定值相同。
