# AnyMotion 官方源码与论文手稿

- **作者：** Ziqi Fan。
- **项目：** <https://fan-ziqi.github.io/anymotion/>。
- **版本：** [固定源码 5c5a24d](https://github.com/fan-ziqi/anymotion/tree/5c5a24ddf89998cc13be3d249146c6f9efbb98b3)；主仓 Apache-2.0，第三方组件与模型资产另查。
- **核对范围：** [作者论文 LaTeX 正文与附录](https://github.com/fan-ziqi/anymotion/blob/5c5a24ddf89998cc13be3d249146c6f9efbb98b3/paper/main.tex)、README、编译器、AnyFlip CLI、浏览器执行入口。项目页仍标公开 arXiv ID 待定。未执行本地优化、训练或硬件部署。
- **通读：** 已完成

AnyTO 将接触相、目标、硬件与间隙等声明编译成约束优化问题；AnyFlip 和 AnyTask 消费同一编译器。发布材料分别报告求解、轨迹审计和闭环通过结果。浏览器展示执行导出的策略或查看参考轨迹，不是在浏览器调用 IPOPT 冷启动求解。
