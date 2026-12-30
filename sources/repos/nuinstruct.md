# NuInstruct 官方数据仓库核查

- **原文：** <https://github.com/xmed-lab/NuInstruct/tree/c93a7667f40bee5253c2585ec67b41e1a4ead31e>
- **论文：** <https://arxiv.org/abs/2401.00988v1>
- **通读：** 已完成
- **核对范围：** 固定 SHA 全部 README、文件树、训练文件 LFS 指针、实际验证与测试 JSON 完整下载至内存并逐条解析；未下载训练 LFS 二进制对象或底层图像，未运行模型。
- **入库日期：** 2026-12-30

仓库10项（含目录）、无 LICENSE、没有训练/推理/评测脚本或模型权重。README 将图像指向 [nuScenes](https://www.nuscenes.org/)，标注另给 [Google Drive 入口](https://drive.google.com/file/d/1ybwvgnPFRVwmEAJudWwnGQ8wLitzQ82O/view?usp=sharing)。训练 `annotations/train.json` Raw 为134字节 Git LFS 指针，sha256 1ca3b49d37879eaa6213701920fadf57017bdd7f7b2a820566fa85356aab368c，目标286,795,346字节；本次未获取大对象。

| 公开 JSON 文件 | 字节 | 独立解析条数 |
|---|---:|---:|
| val.json | 60,073,671 | 15,046 |
| test.json | 64,472,168 | 16,129 |

两文件都有6感知、4预测、6正风险、1规划理由及risk-non负例，负例非论文第18项任务。实际字段 `task, qa_id, img_paths, Question, Answer, sampe_list`（README 写 `img_path/sample_list`，拼写不同）；图像路径按摄像头字典组织。测试risk-overtaking3条、risk-braking3条、risk-non1077条，验证相应2/6/979条，类别不均衡，应按任务汇报。以上是仓库 JSON 实测计数，不与论文91,355全量问答或 DriveMM 16,147测试样本口径等同。无独立运行的生成/评测代码，商业/再分发前核查标注及 nuScenes 各自许可。

- [论文归档](../papers/nuinstruct-arxiv-2401-00988.md)
