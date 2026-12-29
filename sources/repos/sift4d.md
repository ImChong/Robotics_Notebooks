# SIFT-4D 推理及评测源码

- **代码：** [固定提交](https://github.com/ZhengXunzhi/SIFT-4D/tree/bb9c9d67bc495ef138c45bd25e64127c39688cf6)
- **项目：** https://zhengxunzhi.github.io/sift4d/
- **论文：** https://arxiv.org/abs/2612.40950v1
- **权重：** [HF 固定 revision](https://huggingface.co/Sychnajksdf/SIFT-4D/tree/56e05d99b4827b6d0b158a31246e01253e1947af)，非 gated，FP32 safetensors 5,437,990,792 bytes，模型卡未声明单独许可证。
- **核对范围：** 项目页面、README、LICENSE、demo.py、sift4d model/encoder/decoder、evaluate.py、stereo4d data/metrics、模型卡，28 Python 文件 AST 解析成功。无权重下载、无运行推理或未经明确授权的作者代码执行。
- **通读：** 已完成
- **许可：** 根 LICENSE 明确仅为第三方组件条款，不授予 SIFT-4D 原创贡献许可；DA3-GIANT 原权重 CC BY-NC 4.0，VGGT 自有条款。公开可下载不等于无条件开源。

demo.read_clip 目录排序或 Decord 取帧，load_images 对齐14像素 patch；load_model meta 分配、FP32 safetensors strict=True，predict 验证 [1,T,3,H,W]，CUDA 需 BF16，dense head保持 FP32。aggregator 编码一次，depth+rays生成点图，camera拟合可选；遍历目标 time tokens，运动解码器利用全视频，再将 motion head 限制于首帧 query grid，首帧学习自位移也保留；保存 .npz depth、pointmaps、tracks、c2w/intrinsics、rgb、frame indices。发布实现不是证实任意源帧输出全部轨迹。
evaluate.py 读取本地 manifest（每源唯一24连续帧）、motion_tracks.npz 和原始轨迹，在首相机坐标系固定变换，首帧投影对齐 grid；score_tracks 用 GT valid mask、共享 median radius scale（不拟合旋转平移），位移另计以首帧为参考，summarize 每窗口等权。该 release 无原测试清单、动态标注及训练 RL controller，README TODO 待开放；不能完整复现表2。

[独立节点](../../wiki/entities/paper-sift4d.md)
