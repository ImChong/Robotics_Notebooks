# V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning

- **类型：** 原始论文 / 立场论文
- **论文：** <https://arxiv.org/abs/2603.14482>
- **核对日期：** 2026-12-25
- **版本：** arXiv:2603.14482v3（2026-06-11）
- **通读：** 已完成
- **核对范围：** 37 页 PDF，§1–5、图1–14、表1–14，附录A–D（预训练、蒸馏、各探针协议、消融）；既有2026-12-07通读记录并与当前 PDF 核对；官方共享仓 README、app/vjepa_2_1/train.py、模型 predictor 和 YAML 静态复核。
- **代码：** <https://github.com/facebookresearch/vjepa2>（主体 MIT）
- **作者：** Lorenzo Mur-Labadia、Matthew Muckley、Amir Bar、Mido Assran、Koustuv Sinha、Mike Rabbat、Yann LeCun、Nicolas Ballas、Adrien Bardes
## 原文要点与证据边界

- §2.3.1 加 visible context loss；若简单复制 context 产生捷径/损害全局识别，采用依据最邻近 masked token 时空距离反比平方根权重与 progressive warm-up。仅加 context loss ADE20k 22.2→33.9 mIoU、NYUv2 RMSE0.682→0.473，SSv2 72.8→62.5、IN1K82.2→72.6；多层监督恢复全局（SSv2 72.0、ADE20k38.6、NYU0.463）。不是所有任务同时无代价改善。
- §2.3.2 多层3个中间+最终层拼接融合，为4层输出分别施加目标与 context loss；§2.3.3 VisionMix163M 将1M图像换为 LVD142M，约19M视频，重调数据源采样；§2.3.4 图像与视频 tokenizer 分开，图像不再重复16次；§2.3.5 cooldown 64帧384像素。
- Appendix B 蒸馏用冻结2B ViT-G 教师，学生仅最终层目标监督；学生 EMA 供最终发布、不进入损失。阶段一低分辨率16帧256，阶段二64帧384。ViT-B/L 为蒸馏分支，ViT-g/G 为预训练分支。
- Table6 机械臂每技能10任务，一张 A100，H=1、800 samples×10 iter、约3秒，相同设置 Reach/Grasp/PickPlace V2→2.1 为100/60/80→100/70/80%；H8、300×15、14秒→100/80/80%，后者也改变搜寻预算不宜归于同因素。失败可由夹爪时机引起。
- Table7 导航为开环轨迹预测，不是在线到达：NWM103.2秒 vs 2.1 ViT-g10.6秒，平均 normalized ATE 3.032→2.975、RTE0.696→0.690；480候选2s/4fps、3DoF、8步 DDIM vs SD-VAE 至少128步。训练专门导航 CDiT，不是 encoder 单步直接输出路线。
- 官方源码 `app/vjepa_2_1/train.py` 实际返回 z_pred/z_context，分别 masked / context loss，`predict_all` 门控，`compute_mask_distance`，目标特征按层 LayerNorm，EMA 更新。公开训练 config 对应 `configs/train_2_1`。2.1 共享 V-JEPA 2 仓而不同论文、权重、预训练模块；README 仅给通用 AC 原版 checkpoint/入口，未确认论文2.1机器人/导航专属端到端部署齐备。

## 对 wiki 的映射

- [独立详情](../../wiki/entities/paper-sa-2603-14482-v-jepa-2-1-unlocking-dense-features-in-video-sel.md)
