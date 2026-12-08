# RobotEra Fast-RUA：训练和推理源码

- **类型：** repo
- **固定版本：** [172d879753d07ed73526185e2f9de4a3bc79bb11](https://github.com/roboterax/Fast-RUA/tree/172d879753d07ed73526185e2f9de4a3bc79bb11)
- **许可：** 仓库 Apache-2.0，第三方模型和数据另按各自条款。
- **核对范围：** README、真机部署文档、`harness/src/rua_harness/benches/run.py`、`runtime/episode.py`、`robot/proxy.py`、`vision/scene.py`、`serving/local_gateway.py` 及 SFT 导出入口。
- **通读：** 已完成

## 公开工件

- [模型集合](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)包含最初 5 个检查点。公开文件列表核验：[27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL/tree/5b1079a212feeb20c649c516d46acc64227d5a44)（44 次更新；不能拿它替代论文第 30 次曲线点）、[27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real/tree/77f167782d73a411d4f84646ed8eca9b7bcce2b1)（面向 FR3，另含 11 个定制仿真任务族的 SFT 数据）。两页均标 Apache-2.0。
- [Qwen4-35B-A3B-SFT](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT/tree/a7bf4e803424a40e11af8f10bb3c2283624bc07b)是 12 月 7 日后续工件，不是论文 v1 的实验模型；公开文件清单未提供独立许可标签，不将代码许可套用到该权重。
- [Action SFT 数据固定版本](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action/tree/888ac4a21f3c584c4992bb11f3db1185fd11c716)含 33,932 训练与 255 验证决策回合样本、JSONL、索引及 4 个图像分片；不是 34,187 个独立机器人回合，也不是完整 VQA 教师集或在线 RL 回合。数据卡标签为 `other`，按其来源和适用许可使用。
