# EmbodiGrade 公开数据集

- **数据：** <https://huggingface.co/datasets/meituan-longcat/EmbodiGrade>
- **固定版本：** <https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/2b61a2ceaa6ed9a09a224a7d03f44d60d5c1088a>，2026-12-18 18:42:16 UTC 最后更新；2026-12-25 API 复查与12月21日旧记录相同。
- **元数据：** 公开、非 gated；API usedStorage=109,627,674,435 bytes，非本地解压占用。
- **核对范围：** HF API、树目录、实际 split 的 meta/info.json、三个包 README（bench/suites、datasets、assets）；未下载大型场景/轨迹视频、未执行 rubric 或模型。
- **通读：** 已完成

## 公开范围

- `bench/suites/basic_skills_60` 实际60个目录，`real_tabletop_manipulation_50` 50个目录；均为 Newton 仿真，任务执行可能加载 rubric，应使用可信版本。另50个移动操作与 ICL 数据未见发布目录。
- `datasets/sim/train` 950 episodes / 627,702 frames，`sim/eval` 740 / 334,664；均 Dual-YAM、30 Hz、LeRobot v2.1。train meta total_tasks=97 不等于95个有示范的 active prompts，训练指南明确95×10。
- `datasets/real/train` 210；`datasets/real/eval/position` 210、`object` 120、`action_direction` 80、`action_leftright` 210。真实 ARX X5 录制 metadata 均30 Hz；620留出开环轨迹。各 split 元数据的 total_tasks=178 是共同标签目录数，不代表该 split 的独立任务数。
- 2,520 episodes / 7,560 video streams（后者为 README 三流/episode的库存声明），不含权重。资产 README 明确 1214 scenes、2421 layouts、模型 checkpoint 不随包。以论文、数据 README 和评测协议固定 2421 布局计算 7263 trials；网站 guide 提到2431 task items 的目录数不宜直接当正式评测分母，未成功重新解压完整 gzip catalog。
- README 下载包大小：23.62GB 零样本、78.48GB 少样本、7.75GB资产。数据原作 MIT 条款不扩展到第三方资产、人物肖像、模型及 tokenizer；AgiBot 指定资产 CC BY-NC-SA 等单独条款，NVIDIA Factory M16 nut BSD-3-Clause，需逐包核对 attribution。

## 来源

- [Zero-Shot suites README](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/2b61a2ceaa6ed9a09a224a7d03f44d60d5c1088a/bench/suites/README.md)
- [Few-Shot recordings README](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/2b61a2ceaa6ed9a09a224a7d03f44d60d5c1088a/datasets/README.md)
- [Assets README](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/2b61a2ceaa6ed9a09a224a7d03f44d60d5c1088a/assets/README.md)
- [EmbodiGrade 知识节点](../../wiki/entities/paper-embodigrade.md)
