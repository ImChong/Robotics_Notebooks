# PointmapVLA 官方代码与权重核查

- **代码：** https://github.com/DAVIAN-Robotics/PointmapVLA
- **固定提交：** [e60f2cb61fb51037772b203bb1da4094bbb1c772](https://github.com/DAVIAN-Robotics/PointmapVLA/tree/e60f2cb61fb51037772b203bb1da4094bbb1c772)
- **论文：** [arXiv:2612.43639v1](https://arxiv.org/abs/2612.43639v1)
- **项目页：** https://godnpeter.github.io/PointmapVLA-projectpage/
- **许可：** LICENSE 为 MIT，基于 starVLA；各数据与依赖许可单独核对。
- **核对日期：** 2026-12-31

## 实际运行入口

- README/docs/evaluation.md、training.md 指明 Ubuntu 22.04/Linux CUDA 12.8，训练环境 PyTorch 2.7.1/Transformers 5.3.0；微调至少4 GPU，有80GB配置。代码只面向模拟 benchmark 的微调和评测，完整预训练及真机代码未纳入。
- `scripts/eval/run_eval_libero.sh` 启动每 GPU 的 `deployment/model_server/server_policy.py`，客户端 `examples/simBenchmarks/LIBERO/eval_files/eval_libero_vec.py` 读取仿真、`libero_pointmap.py::derive_from_obs` 用共享 `pointmap_math.py::derive_pointmap/world_to_base` 从 Z 深度生成与 RGB 对齐的机器人基座系点图（OpenCV、像素中心+0.5、camera-to-world wxyz；base quat xyzw）；RGB/点图同步旋转、resize，invalid 零与 mask。训练数据只储 depth/calibration，load-time derive。
- 服务器 `PolicyServerWrapper` checkpoint 握手校验 uses_pointmap/frame/状态布局，`PointmapVLA::predict_action` 缓存点图、编码图像/指令、构造 layer hidden 与 state anchor，调用 `PointmapVLAActionHead.predict_action`，归一化动作返回 wrapper，按 dataset_statistics.json 反归一化、6D rotation 转 axis-angle。客户端执行完整 chunk。LIBERO 2 camera、11D state（位置3/旋转6/夹爪2），不等于 17D 预训练接口。WebSocket 无认证，默认 loopback。
- 9份关键 Python 文件 AST 通过：libero_pointmap/model2libero_interface，server_policy/policy_wrapper，framework PointmapVLA，QWen3_5_pointmap，PointmapVLA_ActionHeader，pointmap transform/math。固定提交的纯 NumPy pointmap_math 完整执行7项合成断言：dtype/mask、像素中心、无效点零、相机外参、平移恢复与旋转基座。未安装完整 GPU 环境/加载权重/运行机器人。

## 权重公开状态

2026-12-31 HF API 确认七个公开 MIT 模型：PointmapVLA-{Pretrained,LIBERO,RoboCasa}、Longer-{Pretrained,LIBERO,RoboCasa}、Stage1-Pretrained。原始及 Longer 完整 checkpoint 每套3个 safetensors 分片约10.884 GB，Stage1 两分片9.756 GB（只读文件清单，不下载）。固定 Longer-Pretrained revision `4ebf1b01a99442504ecd46a53abe046b123137be`；Longer-LIBERO `0a80478fa461661242a61b85300eab1e12f25d1a`、Longer-RoboCasa `88c46f4f4290992ca8c34ed77527e49c37adae6a`。RTX3070 8GB 无法直接容纳完整权重和运行时。具体模型、LIBERO/RoboCasa RGB/action 及配套 depth/camera 数据可从 [HF collection](https://huggingface.co/collections/DAVIAN-Robotics/pointmapvla-6ad5c4aca150e48c97576ffd) 选择，部分预训练源见论文。

- **映射：** [论文归档](../papers/pointmapvla_arxiv_2612_43639.md)、[项目页归档](../sites/pointmapvla.md)、[详情](../../wiki/entities/paper-pointmapvla.md)
