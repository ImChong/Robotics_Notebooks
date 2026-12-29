# Nav2 AMCL 官方配置文档对照

- **官方配置：** <https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/others/configuring_amcl/>
- **Humble README/API：** <https://api.nav2.org/nav2-humble/html/md_nav2_amcl_README.html>
- **旧地址：** <https://docs.nav2.org/configuration/packages/configuring-amcl.html> 目前显示文档搬迁，采用新版本 URL。
- **核对范围：** 2026-12-29 Rolling 官方 AMCL 参数说明与示例全文；对照 Humble 1.1.18 固定源码构造器、initParameters、dynamicParameters、bringup YAML。不是把 Rolling 文档当 Humble 配置。
- **通读：** 已完成

主要参数分组与 Nav2 AMCL 运行含义、默认差异见 [实现节点](../../wiki/entities/nav2-amcl.md) 与 [固定源码归档](../repos/nav2-amcl-humble.md)。Rolling 文档包含 random_seed、introspection_mode、bond_heartbeat_period 和 QoS 覆盖；不把新版本配置可用性外推 1.1.18。pf_z 文档列默认0.99且称2.33为99百分位；源码直接使用该值作为 z 分位数。两种属性不能混同。Humble 默认 recovery_alpha_fast/slow 为0；文档建议值 0.1/0.001 需同地图回放对照，不是默认打开恢复。默认 likelihood_field 不读取 do_beamskip；需 likelihood_field_prob，且收敛后才过滤。示例模拟时间需与真实时钟不同配置。默认 z_hit=.5 z_rand=.5 z_short=.05 z_max=.05，后两项只在 beam 中起效，选 beam 需重新核对四项和与评分行为。

原始参数与示例由官方维护，本归档保留核对边界和来源，不复制文档全文。
