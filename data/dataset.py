import torch
from torch.utils.data import Dataset


class TokDataset(Dataset):
    def __init__(self, data: torch.Tensor, block_size: int):
        if block_size < 1:
            raise ValueError("block_size 必须 >= 1")
        self.data = data
        self.block_size = block_size
        self.stride = block_size
        self.starts = range(0, max(0, len(data) - block_size), block_size)

    def __len__(self) -> int:
        return len(self.starts)
    
    def __getitem__(self, idx: int):
        start = self.starts[idx]
        x = self.data[start : start + self.block_size]
        y = self.data[start + 1 : start + self.block_size + 1]
        return x, y
