# MemSeek 全身搜索与召回遥操作示范集

- **类型：** dataset / LeRobot v2.1
- **数据：** <https://huggingface.co/datasets/sehoonha/memseek-dataset>
- **固定版本：** [51c87beda95eaabb54b60996e6090687365146a5](https://huggingface.co/datasets/sehoonha/memseek-dataset/tree/51c87beda95eaabb54b60996e6090687365146a5)，HF API public 非 gated；usedStorage 326,553,756,287 bytes（约326.55 GB，不等于本地最小复现下载量）
- **机构：** 论文 MemSeek 团队
- **许可证：** 数据卡 License TBD · Citation TBD，许可与商用条件未明确。
- **核验日期：** 2026-12-29
- **核对范围：** 数据卡全文、HF API 21,900 文件路径元数据及38份固定版 meta/info.json，3任务真实 data parquet、毛巾任务一组 annotation/phase/camera parquet、joint_units.json 和 episodes.jsonl；aligned_extras 样本 >12MB 未下载，未下载全部媒体或特征文件。
- **通读：** 已完成（公开数据说明及采样记录，非完整326GB逐帧阅读）

## 元信息与真实采样

38任务2,167 episodes、6,523,199 frames / 30 fps = 60.39999h。API 路径核对：data/video/aligned_extras/annotation/phase/camera 每类2167，DINOv3和SigLIP各4334（索引+pool）。38 meta 中27标准/10 标准+raw 双字段/1高分辨率；37任务376×672，`pick_tennis_racket_place_black_chair` 720×1280。所有 info features 缺列 action.hand_action 和 action.camera_action，数据卡列有，**实读三个 schema 各一条 parquet 均存在**，避免按元数据直接删字段。

三样本：`pick_towel_on_black_table_put_inside_laundry_basket` 初始回合3061帧（包含 raw 双字段）、`Pick_up_the_LAN_cable_on_the_carrier_and_place_it_on_the_table` 3706帧、`pick_tennis_racket_place_black_chair` 3184帧。数据字段 observation.state 76、action.latent_state 64、action.measured_state 65、action.hand_action 12、action.camera_action 2；9,951行均有限、维数正确、frame_index 逐序。数据卡写手12∈[0,1]，实际样本毛巾手范围[0,1]。joint_units.json 标注 MJCF 转换及 raw/converted 记录，不把 measured state/latent 当论文47维目标输入。

毛巾3061帧的 data、target_phase_v5、camera_track_v1、annotation 逐帧索引齐整；phase code0/1/2数2253/458/350，实际 parquet schema label BOA/BOS_MEM/BOS_EXPLORE，target_names laundry_basket1681、brown_cloth1380；camera pose_ok 全3061为 true，时间戳单调、均值间隔约33.398ms、首尾102.199s。仅记录字段与样本一致性，不代表自动标注无误、模型复现或真机运行频率。

## 映射
- [MemSeek](../../wiki/entities/paper-memseek.md)
