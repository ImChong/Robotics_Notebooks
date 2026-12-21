# facebookresearch/RoLT 官方实现

- **机构：** Meta（Meta）
- **代码：** <https://github.com/facebookresearch/RoLT>
- **核查版本：** [d1e69f5](https://github.com/facebookresearch/RoLT/tree/d1e69f532764aaa372182d382e853433179c7203)
- **许可：** 仓库 CC BY-NC 4.0；论文 HTML 的 CC BY-NC-SA 4.0 不等于代码许可。
- **核对范围：** 官方 README、目录、训练/评测 shell 入口、LIBERO 文本编解码和推理服务调用链；静态核对，不是全仓源码审计或运行复现。演示视频随 README 链出，未逐帧核对。
- **通读：** 已完成

## 入口与边界

- `scripts/train.sh` 分基准下载数据、必要时预处理，然后训练目标模型与 DFlash 草稿；`scripts/eval.sh` 启动对应评测和推理服务，默认从本地训练目录加载权重，可指定检查点。未核实官方预训练好的 RoLT 权重下载入口。
- LIBERO 的评测通过 Unix socket 调用 vLLM 服务，传图像、指令和已经承诺的动作文本；`plan_codec.decode` 解析后对平移做线性插值、对旋转做 Slerp，再向仿真器推进。
- 代码的 LIBERO 简化器按时间插值误差迭代拆分区间；保留端点和夹爪事件。论文描述与发布代码不一定逐行相同。
- 公布的是基准训练和仿真评测，不是真机适配包。未下载模型/数据或运行 GPU 仿真。

## 对 wiki 的映射

- [RoLT 详情](../../wiki/entities/paper-rolt.md)
