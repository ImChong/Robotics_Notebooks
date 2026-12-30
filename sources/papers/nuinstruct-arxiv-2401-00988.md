# Holistic Autonomous Driving Understanding by Bird's-Eye-View Injected Multi-Modal Large Models

- **原文：** <https://arxiv.org/pdf/2401.00988v1>（2024-01-02）
- **发表：** CVPR 2024，pp.13668–13677，[正式论文入口](https://openaccess.thecvf.com/content/CVPR2024/papers/Ding_Holistic_Autonomous_Driving_Understanding_by_Birds-Eye-View_Injected_Multi-Modal_Large_Models_CVPR_2024_paper.pdf)，[正式补充材料](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Ding_Holistic_Autonomous_Driving_CVPR_2024_supplemental.pdf)，DOI 10.1109/CVPR52733.2024.01297。
- **作者：** Xinpeng Ding、Jianhua Han、Hang Xu、Xiaodan Liang、Wei Zhang、Xiaomeng Li。
- **机构：** 香港科技大学、华为诺亚方舟实验室、中山大学。
- **数据：** <https://github.com/xmed-lab/NuInstruct>
- **通读：** 已完成
- **核对范围：** arXiv v1 完整19页（4,916,233字节），正文 §§1–6、公式、表1–6，参考文献及附录 §§7–8、表7、图6–12、Algorithm1–17；CVF 正式 PDF 和补充件直接访问403，索引/正式出版信息可访问，本次全文依据 arXiv，不声称 CVF 接收版逐页核对。未逐条打开参考文献。
- **入库日期：** 2026-12-30

## 主要机制

nuScenes 提供6相机与2Hz annotated keyframe；形成 scene/frame/ego/instance 四张表，关联位姿、速度、相机框、路信息及同一实例跨帧 ID。采样三关键帧（过去/当前/未来）；感知 SQL 查询距离、速度等，再产生预测、各风险类型、规划解释。17任务为6感知+4预测+6风险+1规划。生成 QA 用模板或 GPT-4 表述，人工或 LLM 验误；不能视为全部人工验证。850视频、11,850关键帧、55,204不同实例、295,828次出现、91,355 QA；视频7.5:1.5:1.5切分。附录 Alg2、11有可疑比较条件/重复变量，不是可运行实现。

BEV-InMLLM 使用预训练 BLIP2、MiniGPT-4、Video-LLaMA，加入 ST-Adapter（图片基座）、MV Q-Former，得到多视角语义；冻结 BEV 提取器，由指令 tokens 与 BEV query 读取空间信息，交叉注意力残差注入完整视图视觉序列，再压缩进 LLM。默认6视角、3帧、224图像、200×200 BEV、32 MV/BEV queries、1408维、AdamW1e-4、20 epochs。训练原骨干固定，仅训练新模块。模型输入用已有视觉信息，未来帧作为标签，不等于预测可直接读取未来。

## 实验

表3同训练设置，MiniGPT4距离MAE30.2→28.6(MV)→23.6(BEV)，motion8.7→7.2→4.2，接近风险7.8→15.5→17.3，规划BLEU26.3→32.3→35.6。Video-LLaMA分支 count2.4→4.2、status19.6→19.0说明非全部提高。表5 Whole Base12.4→22.2（+9.8分），去视频21.0、去MV21.6、去BEV20.1。表6c 16/32/64 queries Whole21.0/21.5/21.6，折中32。表6b 加指令 tokens spatial MAE15.3→13.9，Whole20.1→21.5。论文明确缺少交通灯信息和3D检测任务。所有为作者离线测试，MAE/Accuracy/mAP/BLEU 互异，不能解释为实车安全率。

原文仓库发布的是标注及说明，不是完整模型实现；实际 val/test JSON 计数见[数据归档](../repos/nuinstruct.md)。
