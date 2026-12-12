# Error Detection in Egocentric Procedural Task Videos

- **类型：** CVPR 2024 正式论文、作者公开 PDF 与补充材料
- **作者：** Shih-Po Lee、Zijia Lu、Zekun Zhang、Minh Hoai、Ehsan Elhamifar（Northeastern University / Stony Brook University）
- **论文：** [作者 PDF](https://www.minhhoai.net/papers/CVPR24_ErrorDetection.pdf) · [CVF 正式页面](https://openaccess.thecvf.com/content/CVPR2024/html/Lee_Error_Detection_in_Egocentric_Procedural_Task_Videos_CVPR_2024_paper.html) · [补充材料](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Lee_Error_Detection_in_CVPR_2024_supplemental.pdf) · [DOI](https://doi.org/10.1109/CVPR52733.2024.01765)
- **项目：** [EgoPER 作者项目页](https://www.khoury.northeastern.edu/home/eelhami/egoper.htm)
- **代码：** [EgoPER 官方仓库固定提交 7740723](https://github.com/robert80203/EgoPER_official/blob/7740723201f8698cb888605eefe53bb29d28bb7a/README.md)
- **核对范围：** 作者 PDF 12 页（§1–6、图表与指标）、CVF 补充材料 S.1–S.4；固定版本 README、I3D/ActionFormer 数据与配置边界、训练和评测入口，静态阅读，未申请数据或运行训练。
- **通读：** 已完成

## 一手材料核对

- §3–4 的 28 小时共 386 段、五个备餐任务；错误类型含漏步、多余、修改、执行失误、纠错。补充材料列出任务图与脚本如何引导录制，错误不是无干预自然采样。
- §4.2.3 检测需要整段视频，先分割、再按动作原型相似度找异常，漏步则另用序列匹配；EgoPER 骨干试验只使用 RGB。表 3 的 ActionFormer 版本平均 EDA/AUC 为 57.0%/62.0%，不代表五类子任务都达到这个数。
- 固定源码中 [`run_EgoPER_train.sh`](https://github.com/robert80203/EgoPER_official/blob/7740723201f8698cb888605eefe53bb29d28bb7a/run_EgoPER_train.sh) 对应先训 TAS、再从 checkpoint 带 CSPL 训练；[`run_EgoPER_eval.sh`](https://github.com/robert80203/EgoPER_official/blob/7740723201f8698cb888605eefe53bb29d28bb7a/run_EgoPER_eval.sh) 分别调用 `test.py` 和 `test_ed.py`，后者加载 EMA 参数、用训练集聚类、用验证集标阈值，再在测试集保存预测；`metric_vis.py` 区分动作、执行错误和漏步三种指标路径。
- 代码可公开读，原始视频、标注或预提取特征的下载需按作者 README 申请；公开论文不等于原始视频可直接再分发。

## 对 wiki 的映射

- [EgoPER / EgoPED 论文节点](../../wiki/entities/paper-sa-ego-119-error-detection-in-egocentric-procedural-task-vi.md)
