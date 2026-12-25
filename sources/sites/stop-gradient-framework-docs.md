# Stop-gradient 官方框架文档

- **类型：** 官方 API 文档
- **版本：** PyTorch 2.9 文档，JAX 在线文档
- **核查日期：** 2026-12-25
- **核对范围：** 通读 PyTorch 的 Tensor.detach、torch.autograd.grad 和 JAX 的 jax.lax.stop_gradient API 正文。另核对 PyTorch Autograd mechanics 的局部梯度控制小节和 JAX Autodiff Cookbook 的停止梯度示例。
- **通读：** 已完成

## 核对要点

- JAX 的 `jax.lax.stop_gradient` 直接返回输入值。前向模式与反向模式的自动微分都把这个值当作常量，嵌套求导同样遵守这一规则。[JAX API](https://docs.jax.dev/en/latest/_autosummary/jax.lax.stop_gradient.html)
- PyTorch 的 `Tensor.detach()` 返回与原张量共享存储的张量，并断开原来的反向图和前向 AD 梯度。对任一张量的原地写入可影响另一张量。[Tensor.detach](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.detach.html)
- PyTorch 的 `torch.autograd.grad` 可按输入检查某个损失的梯度。允许未使用输入时，`materialize_grads=False` 下该输入返回 `None`。[torch.autograd.grad](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.grad.html)
- 叶子参数的 `requires_grad` 与代码块的 no-grad 模式有各自的控制范围。JAX 的 TD(0) 示例把同一网络计算的目标当作当前梯度计算的常量。[PyTorch Autograd mechanics](https://docs.pytorch.org/docs/2.9/notes/autograd.html#locally-disabling-gradient-computation) · [JAX Stopping gradients](https://docs.jax.dev/en/latest/301/cookbook.html#stopping-gradients)

## 对 wiki 的映射

- [Stop-gradient（停止梯度）](../../wiki/concepts/stop-gradient.md)
