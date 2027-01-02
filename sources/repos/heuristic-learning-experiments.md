# heuristic-learning-experiments

- **类型：** repo
- **原始仓库：** [koriyoshi2041/heuristic-learning-experiments](https://github.com/koriyoshi2041/heuristic-learning-experiments)
- **固定版本：** [1eee18e784b768a96a762386da5f245502f4fa72](https://github.com/koriyoshi2041/heuristic-learning-experiments/tree/1eee18e784b768a96a762386da5f245502f4fa72)，2027-01-02 核对。
- **论文：** [arXiv:2612.48218v1](https://arxiv.org/abs/2612.48218v1)
- **许可：** MIT；外部环境、素材和数据依各自条款。
- **核对范围：** README、EXPERIMENTS、DATA、SOURCES、LICENSE，`verify.py` 的快速/完整检查入口，`data/O/USAGE.md`、`deploy.py`、`verify.py`、`reference/main_book.json` 和 trials/jobs/routes 三份 CSV。未逐个运行其他实验。
- **通读：** 已完成
- **运行入口：** [data/O/deploy.py](https://github.com/koriyoshi2041/heuristic-learning-experiments/blob/1eee18e784b768a96a762386da5f245502f4fa72/data/O/deploy.py) 将四张 80 格策略表与 16 个 double 边界压成 168 字节；`instrument` 严格小于 0.10/0.085 m 输出两 bit；`receiver` 依据 bit 和当前 L、a 查表，输出 S/T；不调用 LLM。
- **本次实际核验：** 运行作者 `python3 -B data/O/deploy.py 00 0.248 0.683` / `01` 分别输出 S/T；运行 `python3 -B data/O/verify.py` 通过所有断言。原始 6144 行共同工作起点记录重算，计费后 4363 vs 4113、固定规则 4087、完整平面坐标 4439；58 桌双 miss 中 3888 vs 3629。25,000 次按桌分层 bootstrap 重算 +4.069pp [2.832,5.339]。这只是记录复算，不是新仿真。
- **对应节点：** [论文实体](../../wiki/entities/paper-heuristic-learning-leaves-behind.md)
