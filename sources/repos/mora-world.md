# MoRA-World · 实际开放训练和推理实现

- **类型：** repo
- **仓库：** <https://github.com/morphi-ai/MoRA-World>
- **版本：** [7f70b044d5985c1b3a84277e583f9bcc653c9a59](https://github.com/morphi-ai/MoRA-World/tree/7f70b044d5985c1b3a84277e583f9bcc653c9a59)
- **核验日期：** 2026-12-26
- **许可证：** 原始代码 Apache-2.0；H3/SolarWM/适配器权重依 MiniMax H3 Community License，含地域限制，不能等同Apache许可；第三方数据不随发行。
- **通读：** 已完成
- **核对范围：** README、preparation/training/inference/credits、run入口、action_normalization、multiview、memory geometry/bank、DMD infer和schedule、AR rollout、action_map、固定内参函数等11核心Python以及HF公开元数据。未遍历全部训练/蒸馏代码、未取得gated权重、无GPU/模拟器/硬件运行。
- **对应详情：** [MoRA-World](../../wiki/entities/mora-world.md)

## 发布边界

- 12/23 README公告训练/推理代码及四适配器（论文arXiv实际12/24）；HF [模型](https://huggingface.co/morphi-data/MoRA-World) 固定revision 514af5846d1d0a829588294f3ea68eacb100fccd，gated=auto，元数据可读，需申请登录下载；两Conv3D每6,350,156,712 bytes，两Reference每5,177,553,624 bytes（各cam_lora与condition_adapter），合计全部文件23,056,294,723 bytes。适配器不包含H3 33B，需要对应FL2VA/Ref2VA基座、VAE、文本编码等；公开表的BI/DMD四种并未独立承诺发布AR或memory LoRA。HF未下载权重。
- Linux Python3.10、CUDA12.8、Torch2.11，run.py bi/ar/dmd train/infer，check仅DMD。训练示例8GPU/节点，NCCL ZeRO3，BI还需SolarWM H3 Stage0.5 10,500迭代权重；AR要BI父bundle，DMD同BI teacher、AR初始化。明确提供训练入口但完整训练集、OMP场景生成/闭环物理集成、VR服务端和论文双专家SGF实时系统不等于发布。
- 原始clip Reference158帧含video.mp4、camera.npz、prompt、action.npy、reference_render.mp4；Conv3D153帧（也支持158）用eef.npy绝对20维pose生成动作图与delta动作。OpenCV c2w、米单位、每帧时间对齐、末行零padding、N−1实际transition；0闭1开。GPU cache预处理，单视图153 [1,24,45,30,52]，158 [1,24,47,30,52]，anchor[390,96]；固定24fps静音编码，不代表播放fps。图像伸缩832×480而非等比例裁剪。
- 原始action_map.py 以p+R@tool_offset画 marker（AgiBot示例0.14308m，数值动作不变），绿左红右、0.1m坐标轴、半径32–100px；绝对动作归一化代码读取checkpoint mean/std并验证维度和正值，不直接假设所有checkpoint同std。
- 原始multiview.py按L wrist、R wrist、head压实576行，逆拆各自decode；当前public multiview_camera 使用固定focal-only K（WAN_FIXED_FX≈0.50505/FY≈0.89787），与论文一般每视角K记法不同，实际RGB action map renderer仍使用输入像素K。
- AR rollout明确删除target RGB latent、仅observed前缀可用，后续生成记忆写回；Reference依相机检索，Conv3D最近五个完整块而不检索。memory/bank.py 实际5×7×5 frustum、5% overlap、默认read_k=4可配0–5，reject post-cut记录，默认fov_time权重及参数与论文公式一致。DMD公开入口使用SharedStudent单CUDA设备、四步 rollout 输出latents safetensors，可CPU offload KV，再独立VAE解码，不能直接声称复现论文两Blackwell吞吐。
- 固定commit逐文件blob校验11 Python AST通过；实际源码numpy frustum、memory retrieval近远排除/禁止未来信息、delta next grip/translation/rot6D/末行padding和缩放K共10个合成CPU断言通过。无Torch环境，未训练模型或跑正式模拟器。
