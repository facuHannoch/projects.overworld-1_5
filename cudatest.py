import torch, inspect
from torch.nn.attention.flex_attention import BlockMask


print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
print(inspect.signature(BlockMask.from_kv_blocks))
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
