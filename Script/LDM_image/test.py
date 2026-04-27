import torch
import torch.distributed as dist

dist.init_process_group("nccl")
print("hello", dist.get_rank())