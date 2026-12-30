# STSBench 官方代码核查

- **原文：** <https://github.com/LRP-IVC/STSBench/tree/38c5174d793f369b456ba27192b8384261562c0a>
- **论文：** <https://arxiv.org/abs/2506.06218>
- **项目页：** <https://lrp-ivc.github.io/STSBench/>
- **数据：** <https://huggingface.co/datasets/ivc-lrp/STSBench>
- **通读：** 已完成
- **核对范围：** README、MIT LICENSE、requirements.txt、固定文件树、29个Python源码获取与语法静查，核查数据提取/规则挖掘/采样/验证/模型提示/评分入口、五项CPU评分断言。未下载45MB SQLite或安装全套模型运行依赖，未独立跑nuScenes/模型API。

nuscenes_extractor.py map_extractor/scene_extractor/compute_ego_vel写SQLite；mine_maneuvers.py消费帧、track、ManeuverType，定义规则位于annotator/mining/ego.py、consts.py。downsample_maneuvers.py max_nb_samples=50,d_threshold=30.0；verify.py由Rerun和交互控制台处理正负标签。vqa_extractor/base.py生成多选题，分别适配HF、llm、internvl、qwen、senna、omnidrive、drivemm。eval/eval.py查询manually_labeled/in_use/pos_maneuvers，按man.id查答案，is_correct只比较首字符大小写无关，要求输出非空且首字符是答案，不解析自然语言；先子类mean→四类mean→组mean。源代码的5例CPU验证包括A对A、a对A、A后附文本、错误字母、首字母在前的解释被拒。非完整端到端评测。README pip -r requirements 与文件名requirements.txt有差异；eval/eval.py还import prettytable，而requirements未列；模型推理需要LMDeploy/API/Ollama等依赖和授权。根MIT不适用于HF CC BY-NC-SA4.0或nuScenes本体。

- [论文归档](../papers/stsbench-neurips-2025.md)
- [项目页归档](../sites/stsbench-project.md)
