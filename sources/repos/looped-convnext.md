# Looped ConvNeXt 官方源码与模型资源

- **URL：** https://github.com/LouisCroix/looped-convnext
- **固定版本：** ea713e58f043c0b5ac30017171861e45ecc1a122（2026-12-24）
- **官方权重：** https://huggingface.co/Looped-ConvNeXt/Recognition · https://huggingface.co/Looped-ConvNeXt/DINO · https://huggingface.co/Looped-ConvNeXt/Generation
- **论文：** [arXiv v1 全文证据](../papers/looped-convnext-arxiv-2612-37755.md)
- **通读：** 未完成（核读根README、三任务README、生成器目录README/NOTICE/LICENSE、理论感受野、循环主干/训练评测入口相关源码；未逐行审读全部83份Python文件及上游模型资源）。
- **许可：** 公开可读代码、权重并不自动等于开放许可。根仓库GitHub license字段为空，没有覆盖作者代码的根LICENSE；[generation/NOTICE.md](https://github.com/LouisCroix/looped-convnext/blob/ea713e58f043c0b5ac30017171861e45ecc1a122/generation/NOTICE.md) 与 generation/generation/LICENSE 明确作者自有代码/权重/可视素材尚未授权，第三方MIT仅覆盖列明的第三方部分，ImageNet、VAE另有条款。外部复用/分发须先核实作者正式授权；此处只链接并总结公开资源，不镜像源代码、权重或图像。

## 入口与实现核对

| 模块 | 官方源入口与实现 | 数据及复现条件 |
|---|---|---|
| 分类 | recognition/script/run_imagenet_recurrent_cnn_official.sh → imagenet_recurrent_cnn_official.py；recurrent_cnn.py 的 RecurrentCNN 建立 stem、RepeatedStage、单次 downsample、avgpool、head；RepeatedStage.forward 对同一组模块循环并按展开位置设置DropPath；ConvNeXtV2Block含7×7 depthwise、LayerNorm、4C扩张、GELU、GRN、投影及残差 | 官方四卡启动，ImageNet train/val，ARR1=(3,3,3,1)、ARR2=(4,4,4,4)；固定checkpoint 在 imagenet_recurrent_cnn_loop_eval.py 评估不同循环 |
| DINO | dino/script/run_imagenet_recurrent_cnn_dino.sh → imagenet_recurrent_cnn_dino.py，MultiCropModel、DINOHead、DINOLoss、update_teacher；student全部crop、teacher两global crops；更新student后按EMA更新teacher，冻结teacher做kNN/linear | Atto六次循环，dino/dense_pca/run_pca.py 做稠密特征可视化 |
| Generation | generation/generation/train.py → looped_gen/flow.py → HourglassDenoiser.forward（looped_gen/hourglass.py）；stem、stage 与 down 保存 skips，mid Stage 在8×8复用独立块及各自内部state，decode使用skips还原velocity；exit_pass 指早期中间读出，train额外 exit_weight*exit_loss；sample.py 采样并VAE解码 | 编码ImageNet latent约44GB；常规50K/FID 250 SDE、早停10K/FID 50 ODE；额外完整优化器才能恢复训练。README示范.pt，HF实际发布safetensors，须按配置和实现对应结构，不可简单改名。 |

## 本次验证（CPU，不读取权重）

- 官方 recognition/receptive_field/tests/test_stats.py 9/9 断言用例通过。test_theory_and_inputs.py 两个仅NumPy理论函数隔离执行通过：Atto stage1 1–6次覆盖边长13/25/37/49/56/56 cells，后级和ViT支持域检查通过；整套原入口需要torch，其他image/latent/pipeline测试未运行。
- recognition、dino、generation 共83个Python文件 AST解析通过；generation/tests/test_cpu.py 无法运行（缺torch）。非训练、推理功能验证。
- HF公共元数据（三个仓均非gated；模型卡含每目录FP32 safetensors/config.json、inventory.csv和SHA256SUMS，均未声明license）：Recognition revision dee3502c5555c536cb18a02b6f93a9a8b7a0a49d，30份共1,362,616,608 B；DINO revision 6873087a7f0da2fe4ca8a25c0a5df93ac3a45a9c，4份共59,140,824 B；Generation revision eec851c8a259e7a2a2f9d4f6048fc507e12d43cd，23份共7,360,736,168 B。合计57份8,782,493,600 B（约8.78GB/8.18GiB）。
- 未下载大文件/独立哈希或推理，不能视为已复现；模型存在不等于所有训练数据和优化器公开。

## Wiki

- [Looped ConvNeXt](../../wiki/entities/paper-looped-convnext.md)
