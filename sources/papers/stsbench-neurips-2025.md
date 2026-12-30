# STSBench: A Spatio-temporal Scenario Benchmark for Multi-modal Large Language Models in Autonomous Driving

- **原文：** <https://papers.neurips.cc/paper_files/paper/2025/file/d7b7c2ff14a479d574b971fd8a36f3e4-Paper-Datasets_and_Benchmarks_Track.pdf>
- **正式发表：** <https://proceedings.neurips.cc/paper_files/paper/2025/hash/d7b7c2ff14a479d574b971fd8a36f3e4-Abstract-Datasets_and_Benchmarks_Track.html>（NeurIPS 2025 Datasets & Benchmarks，DOI 10.52202/085713-4907）
- **预印本：** <https://arxiv.org/abs/2506.06218>
- **官方附录：** <https://proceedings.neurips.cc/paper_files/paper/2025/file/d7b7c2ff14a479d574b971fd8a36f3e4-Supplemental-Datasets_and_Benchmarks_Track.zip>（25,506,036字节，内含45页137_supp.pdf）
- **作者：** Christian Fruhwirth-Reisinger、Dušan Malić、Wei Lin、David Schinagl、Samuel Schulter、Horst Possegger
- **机构：** 格拉茨工业大学、Christian Doppler嵌入式机器学习实验室、林茨约翰开普勒大学、Amazon（署名作者工作独立于任职）
- **项目：** <https://lrp-ivc.github.io/STSBench/>
- **代码：** <https://github.com/LRP-IVC/STSBench>
- **数据：** <https://huggingface.co/datasets/ivc-lrp/STSBench>
- **通读：** 已完成
- **核对范围：** 正式论文18页正文、表1–2、图1–5、限制、参考文献、checklist；独立45页附录（场景目录、启发式规则算法1、核验案例、表1–12与提示样例中的问题/选项/实际答案；不逐图复核所有视频像素和混淆矩阵单元）。未重新运行全量模型或真实传感器。
- **入库日期：** 2026-12-30

## 方法与数据

43种预定义场景，基于真实3D框、轨迹、标签、自车IMU速度和HD地图，使用规则从nuScenes验证150段挖掘4790候选。降低高遮挡/距车>30m及过代表场景（每类50上限）、最远点采样。1188经3位有欧洲B类驾照者验证，1017多数确认、971最终条目；正场景多数同意，负场景需所有核验者同意。主文平均4.78小时/人、14.5秒/样本，附录记录A/B/C分别8.3/16.0/12.9秒样本处理时间，统计口径不要混合。κ分别.87743/.97742。最终四类102/120/391/358。附录55%单视角、30%双、11%三、4%四，与“全问题跨相机”不同。

表2五次随机负选项（默认5选1），自车/自车-其他/其他/第三方分别宏平均，再四组平均。GPT-4o GT轨迹文本55.27±2.0，InternVL2.5-8B 43.50±3.6，DriveMM多视角44.07±2.8（47.79/61.83/38.70/27.95）；DriveMM第三方互动弱。各类输入不同：LLM真值轨迹，通用VLM逐帧选视角，驾驶模型输入多视角/时序。附录显示遮挡、距离、提示适配、字母偏好、增加真值轨迹可提升或损害表现、选项数敏感。nuScenes数据分布与不足的危险事件，不能评测实际道路安全。后续DriveSink报告相同模型但另轮42.53基线，42.43/42.53=99.8%非绝对准确率。

- [项目页归档](../sites/stsbench-project.md)
- [源码归档](../repos/stsbench.md)
