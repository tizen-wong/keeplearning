# torch.distribute 示例

## 基本原语示例
```shell
# 单节点多进程
torchrun --nproc_per_node=5 distribute/torch/single_node.py
```