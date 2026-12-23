# Movens-Duplex 公开标注与评测输入

- **核查日期：** 2026-12-23
- **训练及验证：** [Movens-Duplex 数据卡](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex/blob/38dc4a6e6ae75ac7d0a044aad08059528e15ee51/README.md)
- **评测：** [Movens-Duplex Bench 数据卡](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/245907cfb74ee638e0398ca33e1cc355c766dff4/README.md)
- **论文与项目：** [论文归档](../papers/movens-live-arxiv-2612-33213.md) · [项目页](../sites/movens-live.md)

训练和验证发布 258,045 / 512 条会话的索引、压缩标注、素材引用与准备脚本，部分音视频另由数据卡指向固定版本的素材档案。重建动作和麦克风训练输入需要 [hfd_data](https://huggingface.co/datasets/Tinghong-Ye22/hfd_data) 的源动作和指令录音，Hub API 标为人工审批，匿名文件请求返回 401。Bench 公开 1,024 条会话的评测输入和打分脚本，包含麦克风片段、视频、初始 G1 姿态等。[评测说明](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md)另列评估器权重和依赖，语音评测的自适应协议可依据实际播报安排打断。

公开索引的训练与评测会话 ID 互斥，但共享 611 个视频路径及部分指令录音、动作序列。1,013 个需回答的评测问题中，60.8% 在公开训练索引中匹配视频路径、最终问题与参考答案。原实验训练清单与公开发布版不同，数据卡提示须拿到原训练清单才能核定其样本。Bench 数据卡还说明作者开发期间曾在该基准比较模型。

两份数据卡均要求沿用素材原始条款，公开托管未附统一的第三方素材再许可。按记录核查署名、非商业及衍生作品限制。评测包还包含 G1 描述及 OMG、OmniHM 评估代码，依附带声明和依赖清单核对。论文附录 I.2 另列 BONES-SEED、AgiBot World 2026、EgoDex、AliMeeting、AISHELL-1、AMI、LibriSpeech 和 DEMAND。
