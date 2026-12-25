# TTT RNN 官方实现

- **类型：** GitHub 仓库
- **代码：** <https://github.com/test-time-training/ttt-lm-pytorch>
- **训练：** <https://github.com/test-time-training/ttt-lm-jax>
- **GPU 推理评测：** <https://github.com/test-time-training/ttt-lm-kernels>
- **论文：** <https://arxiv.org/abs/2407.04620>
- **核对范围：** PyTorch cd831db10c8c9a0f6340f02da5613316a8a92b67 的 README、ttt.py 核心 TTTCache / TTTBase / TTTLinear / TTTForCausalLM 路径；JAX 6f529b124c7fb5879b33c06926408b15add1d82f 的 README、ttt/README.md、scripts/ttt_linear/125m.sh、ttt/train.py、ttt/models/model.py 与 ttt_layer.py；GPU kernels 仅作者仓库页面核实。
- **核对日期：** 2026-12-25
- **源码状态：** 公开教学模型、训练与推理 kernel 仓库；未运行 GPU/TPU 或核验模型权重下载、各数据许可。
- **知识节点：** [TTT RNN](../../wiki/entities/paper-ttt-rnn-2024.md)

## 代码细节

README 的 TTTForCausalLM(TTTConfig()) 构造模型，model(input_ids=...) 获取输出；非加载训练好权重。cache 按层、batch 保存固定快权重与未完成小批梯度。完整块 dual、partial decode primal。实际代码重建 target 为 XV−XK，与残差结构对应；生成时传入 cache_params，不能跨独立 episode 无条件复用。

JAX README 提供 Python 3.11、GPU/TPU requirements、实验 shell scripts 和数据下载；不推荐纯 PyTorch 教学路径复训。

JAX 125M 实验入口为 python3 -m ttt.train，配置 2048×256=524288 tokens/outer batch、4800 steps、AdamW 3e−3、结束学习率1e−5、480步warmup。训练 train_step 用 model.apply 与 cross_entropy_loss_and_accuracy，jax.value_and_grad 后 apply_gradients；TTTBase.ttt 的 vmap+scan 按头与小批处理，process_mini_batch 用 jax.vjp 和因果三角掩码更新。四个核心 Python 文件 AST 检查通过，未运行真实训练。脚本含 sudo chmod -R 777，复现建议用私有可写目录而非放宽宿主共享权限。
