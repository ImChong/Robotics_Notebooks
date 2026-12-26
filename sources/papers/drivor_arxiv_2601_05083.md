# Driving on Registers (DrivoR)

- **类型：** paper
- **作者：** Ellington Kirby、Alexandre Boulch、Yihong Xu、Yuan Yin、Gilles Puy、Éloi Zablocki、Andrei Bursuc、Spyros Gidaris、Renaud Marlet、Florent Bartoccioni、Anh-Quan Cao、Nermin Samet、Tuan-Hung Vu、Matthieu Cord（Valeo.ai 等）
- **会议：** CVPR 2026（官方项目页及仓库）
- **原文：** <https://arxiv.org/abs/2601.05083>
- **版本：** [arXiv v2 全文](https://arxiv.org/html/2601.05083v2)
- **项目页：** <https://valeoai.github.io/driving-on-registers/>
- **官方代码：** <https://github.com/valeoai/DrivoR>
- **权重：** <https://github.com/valeoai/DrivoR/releases>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** arXiv HTML §§1–5、A–I 全附录、14编号表（表4三子表）、全部公式图题、61条引用目录；官方项目页、固定版本仓库 README、模型/特征/agent/训练评分/损失/图像编码器/decoder/配置核心代码、权重 metadata。未逐一视觉检查所有原图、未逐篇读被引论文，未运行完整NAVSIM或下载权重。

## 关键原文结论

- DINOv2 ViT-S LoRA rank32；4路相机各16个 learned register，总64个场景token，原始16k→64约250倍是下游序列长度缩减，非整个模型算力。四层256维轨迹生成与独立评分 decoder；每个 learned query 生成4秒、0.5秒一姿态、8个 (x,y,heading)，64候选。输入为当前帧与ego pose、velocity、acceleration、离散驾驶命令。WTA 人类轨迹监督，评分按oracle六个PDMS分项BCE，重嵌入解码出的数值轨迹并stop gradient，视觉encoder仍共享梯度；无需显式 BEV 监督，但 oracle 依赖地图及标注，不能说无监督。
- NAVSIM-v1 navtest PDMS93.1 (train85k)、93.7(trainval103k)、94.0(+65k合成)、94.6(+134k)，human 94.8 是指标而非人类实车成功率。NAVSIM-v2 corrected EPDMS48.3→52.3→54.6（README正文65k一处52.2，论文和权重名52.3），使用官方修正后结果比较；之前45.3。warmup-two-stage与navhard存在重叠，作者称评测团队同意作验证集；合成增长需数据、计算和版本匹配。HUGSIM 345场景真闭环仿真零样本RC49.8/HD35.7，用作者修复的舒适加速度与heading评测代码复跑各基线，并非实车。
- A100单样本，三次预热/10次forward计时：41M、351 GFLOPs、0.5GB、110ms（107ms编码+3ms其余），GTRS-D ViT-L 321M/1730/1.6GB/400ms，比较不同相机数与图像大小；FVCore省略SDPA，不能解释为全系统9Hz稳定控制。
- 消融 navval 无预训练70.1/ImageNet21k87.5/DINOv2 90；16k token不压缩90.2/平均池89.7/register90.0；1→64候选80.1→90.0，128不再涨；单/双未解耦/双解耦评分84.7/86.8/90.0，单最终分88.2；单token全轨迹90.0、逐姿态token83.9。
- 长轨迹辅助目标 navval PDMS90.0→90.6，但 warmup EPDMS39.4→37.8；v1最终25epoch+trainval，v2 10epoch+train。附录A权重公式：乘性规则门槛×加权行为均值；预测评分只是代理、不能作硬安全证书。缺历史画面导致视觉模糊、转向不足的失败例（附I）。原论文多目标写同一候选min两项之和，公开代码分别取两次min再相加，并对TTC=2 mask、0.5 NC/DDC映射0。
