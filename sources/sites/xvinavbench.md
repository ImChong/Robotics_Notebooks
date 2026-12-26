# XVINavBench 官方网站、榜单和 Home10 发布

- **类型：** website
- **原文：** https://xvinavbench.xvirobotics.com/
- **文档：** https://xvinavbench.xvirobotics.com/docs/
- **榜单：** https://xvinavbench.xvirobotics.com/leaderboard/
- **数据：** https://huggingface.co/datasets/xvirobotics/xvinavbench_home10
- **版本：** 2026-12-26 检查；SDK 0.1.1
- **核对范围：** 官方主页可见文本、开发文档四章、榜单网页与实际公开 standings JSON、HF dataset card及release.json/SHA256SUMS；另核对GitHub README、ACTIONS和SDK核心代码，未执行视频/仿真或下载大资产。
- **通读：** 已完成
- **映射：** [XVINavBench](../../wiki/entities/xvinavbench.md)

主页120扫描11类、1640任务7类别，路线中位18m。文档列RGB、关节、neck pitch接口，50Hz物理/10Hz RGB；决策帧非定频。0.3m stall/新yaw sector预算、300秒单次推理timeout、250000控制步应急；有序和All-Region严格STOP；评分3115units。榜单页面加载JS，从公开 /data/leaderboard-standings.json.gz 实际获取11 runs+2 reference；active release db86dd09833acf7ffbb33da9a56d8a4a9a650e8d318a2a38412431ef40fcabae，7同release排名资格run，最高359/1640（Doubao mixed）21.89%，1025/3115=32.9053分。LightNav-0.5 154/1640 9.39%和444/3115=14.25。LightNav-0在其他release。部分结果未公开逐episode报告，非独立测试；同manifest不是所有模型输入或算力等价。

HF 固定21a8e16771c3b4d897fecf8dbff11ccd3125b016（非gated）。Home10 release 2026-12-22、同步场景资产12-17，400开发episode、10 scenes、official_overlap 0、scene_holdout false；single234/multi53/instruction53/all_region31/backtracking24/abstract5，无precision。release.json宣告runtime_assets_bundled=false，而更新dataset card及HF列表增加单独runtime tar；未下载验证归档。数据许可自定义 LicenseRef-Apache-2.0-No-Claude-1.0，其他资产另有条款。
