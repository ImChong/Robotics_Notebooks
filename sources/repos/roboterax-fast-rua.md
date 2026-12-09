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


## 12 月 7 日发布核对

- [固定 README 发布日志与模型表](https://github.com/roboterax/Fast-RUA/blob/172d879753d07ed73526185e2f9de4a3bc79bb11/README.md)：12 月 7 日的动作数据与 35B SFT 是后续公开工件。性能表述只给相对 27B-SFT 的方向及中位延迟低于其一半，不把论文原有 27B RL 成绩换写到新权重名下。
- [固定数据卡](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action/blob/888ac4a21f3c584c4992bb11f3db1185fd11c716/README.md)明示 research and educational use，以及上游数据条款。其训练分项相加为 33,932；每行对应一个工具决策前缀，含 `id/images/tools/messages/meta`。独立读取训练索引全部 33,932 行及验证文件全部 255 行，两边行 ID 各自唯一，按 episode ID 检查无交集；未读完 1.62 GB 的训练样本正文。数据卡标注 4 个 RGB 分片合计 38,783 张唯一图像，未下载分片。
- [固定导出器](https://github.com/roboterax/Fast-RUA/blob/172d879753d07ed73526185e2f9de4a3bc79bb11/sft/scripts/export_episodes_to_sft.py)：`main` 枚举同时含 `result.json` 和 `transcript.json` 的回合文件夹，`export_episode` 审核 python 工具调用和动作错误，通过 `ImageStore` 缓存相对图像路径；以回合为单位随机划分，写训练、验证和导出摘要。它不直接写 `train.index.jsonl`。以 4 个合成回合做 CPU 冒烟测试：默认排除失败与动作异常各 1 回合，剩余分别进训练和验证，且不生成 token 索引；未运行训练或推理。
- [35B 权重仓元数据](https://huggingface.co/api/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT)列出 `Qwen4MoeForConditionalGeneration` 与 3 个权重分片；配置文本分支声明 256 专家、每 token 选 8 个。权重索引 `total_parameters` 与 API 同样显示 8,759,152，但同一索引的 `total_size` 报 111,929,274,360 字节且 API 分 dtype 统计不一致；未用前端展示的 8.76M 数字解释模型规模，未下载权重或复验延时。
