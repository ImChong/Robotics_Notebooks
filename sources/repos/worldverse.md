# WorldVerse 官方开源推理代码及权重

- **类型：** repo
- **官方仓库：** <https://github.com/YuxueYang1204/WorldVerse>
- **固定版本：** [7533aa9e0ec18255cd756d4e4b038bfcf66953b5](https://github.com/YuxueYang1204/WorldVerse/tree/7533aa9e0ec18255cd756d4e4b038bfcf66953b5)
- **许可证：** Apache-2.0（NOTICE明确）；第三方数据与依赖须单独核对。
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** README、INPUT_FORMAT、ACCELERATION、两个YAML、NOTICE、核心camera_rope/camera_plucker/ar_rollout/ar_attention/camera/scene_package/gs_renderer代码，infer入口、HF两个模型与示例集文件元数据；未通读所有Wan编码器/完整pipeline实现、训练数据未发布，无GPU运行。
- **对应详情：** [WorldVerse](../../wiki/entities/paper-worldverse.md)

## 真实输入和代码边界

- 固定版本实际公开推理而非训练：2026-12-25权重及代码发布；WebUI及专用低显存推理仍列待办。Python3.10+/Torch2.8+。
- `meta.json` 包宽高、prompt、单位、first_frame；`cameras.npz` 4个float32数组：reference/target poses [R/F,4,4]、intrinsics [R/F,3,3]，OpenCV c2w（右/下/前）、旋转正交det1、正焦距零skew；文件名字典序对应相机，target0必须与first_frame pose/K相同。first_frame独立I2V与CLIP输入，从reference attention列表移除。米制divisor5，任意尺度用输入相机中心到中位数距离P90，单视图1；未来目标不影响scale。
- 可选 `geometry.spz`（点转换成高斯）或 `rendering.npy` [F,H,W,5] float32 RGB+camera-Z+opacity，互斥；mask [F,H,W,1] uint8 0/1仅有渲染时有效，非硬复制。深度在alpha>0.5有效像素以P98归一化，AR仅活动窗，RGB/深度/alpha双线性、mask最近邻；输出分辨率整16倍并同步更新K。
- `camera_rope.py` 实际使用精度1e-5的bounded-span分组并对锚rank归零，完全相同anchor拷贝强制复制特征；用int64 rank、固定频率循环分配。Plücker使用像素中心+0.5及16×16 ray packing=1536特征。
- `ARConfig`默认8帧、sink=1、tail=1，chunkwise prefill参考/Sink/Tail，4步复用KV，当前chunk结束写输出再丢弃非保留历史；每窗重算rank，绝非无限缓存全历史。先期生成anchor要通过输入reference传入，不是公开推理入口自动构建整个场景；当前公共包不包含训练、原始重建、在线全局导航/物理控制器。
- `scripts/run.sh`/ `run_ar.sh` 默认单卡CPU offload而非低显存保证；8卡双向SP4×2 CFG，AR SP8。支持SP1/2/4/8，全卡各有denoiser副本；默认SageAttention/FP8，SM90+要求rowwise FP8（A100/A800需禁用），可改SDPA。默认LightVAE Lite decoder另下载；`--check-only` 校验CPU输入/权重头而非前向。输出prediction.mp4与run_info.json；fps参数是导出播放速度。
- HF [WorldVerse](https://huggingface.co/Yuppie1204/WorldVerse) revision 002f4b009ca345f7cd5fa907469f493af38ef7ec（83,387,489,790 bytes），[WorldVerse-AR](https://huggingface.co/Yuppie1204/WorldVerse-AR) revision 706672f6e8392e015944ab6d7c3cac0cd4b240dc（83,555,295,234 bytes）；两者均非gated、Apache-2.0，7分片之外含T5、CLIP、VAE等；[示例](https://huggingface.co/datasets/Yuppie1204/WorldVerse-Examples) revision 4accfdd248210139a0a8421c189245bcc09474e8，27文件/437,565,488 bytes，car/classroom/tiger/vase，未标许可字段；并非训练集。未下载权重或运行GPU。
- 固定commit 8个核心Python文件逐个Git blob SHA匹配并AST通过；原始camera.py五个合成CPU断言（合法pose/K、p90、单相机fallback、resize/crop、非零skew拒绝）通过。当前环境无Torch，不能称RankRoPE/GPU推理已复现。
