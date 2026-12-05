# 两相流求解：既有空气又有水，CFD 到底怎么算？

- **作者：** 自由度FreeDof
- **发表日期：** 2026-12-05
- **原文：** [微信公众号原文](https://mp.weixin.qq.com/s/6R_vskBh9G6JL4VUk4LO4A)
- **资料类型：** 作者教程，不是原始比对试验或新求解器发布
- **核对范围：** 用户提供的 ReadGZH 缓存可读至 §6.1；第 1–5 部分的文字可用，但部分公式缺失，后续正文和参考文献未获得。微信直链未能打开，不将缓存标为全文。
- **通读：** 未完成

## 已核对的主题

- 以封闭容器中上升的气泡为例，从不可压缩、定物性、无相变的两相假设出发，说明界面运动和应力跳跃，再转入固定网格单流体形式。
- 以气相体积分数表征混合单元；区分界面重构、相体积通量、压力校正和表面张力配平。
- 建议逐层检验纯输运、静态压差/寄生流、浮升圆度/上升速度/质心。教材中的基准值来自 Hysing 等人的数值比较，不是教程作者新测结果。
- 未读到完整的 Level Set / 相场比较，未按缓存补写结论或转存正文。

## 独立一手核对

- [Hysing 等的正式论文](https://doi.org/10.1002/fld.1934)及[作者团队公开原稿](https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/HysingTurekKuzminParoliniBurmanGanesanTobiska2007.pdf#page=11)，对应 [Featflow 参考数据](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_reference.html)。
- [Basilisk 几何 VOF 实现](https://basilisk.fr/src/vof.h)与[静态液滴回归测试](https://basilisk.fr/src/test/spurious.c)是独立参考，不是公众号作者的配套实现。
