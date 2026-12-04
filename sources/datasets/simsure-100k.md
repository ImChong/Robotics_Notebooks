# SimSure-100K 发布记录

- **公开版：** [3dailab/SimSure-100K 固定版本 ea5606a](https://huggingface.co/datasets/3dailab/SimSure-100K/tree/ea5606afa9b68ed2b362ffc85216bd3bfa9f2a81)；实际解析该版本 index.parquet 得 85,879 行，其中 19,585 行为铰接对象，引用 89 个分片，与数据卡吻合。
- **需接受条款版：** [3dailab/SimSure-100K-terms 固定版本 985f10c](https://huggingface.co/datasets/3dailab/SimSure-100K-terms/tree/985f10c4a0afa442f69d4ccef2c75f611405b524)；核对访问门槛及元数据，未接受条款或尝试下载受限文件。
- **发布内容：** 主仓分片提供 MJCF 碰撞体版本、URDF、物性及交互描述；交互描述、夹爪抓取记录按可用性提供。原始可视网格和纹理由来源库单独获取，Newton USD 可用官方工具转换，不能把这两类文件写成主仓默认随包。初版公告列明不包含 CC BY-SA 或 GPL 资产和 3DCoMPaT200。各对象沿用数据来源许可，按索引逐件核对。
- **复验边界：** 未批量下载或重跑全量资产，不把 tar 分片数当成资产数。论文、公开卡与受限发布口径分别记录，不将论文的 104,904 当成免申请可下载量。
