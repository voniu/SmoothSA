import torch
import torch.nn as nn

class SlotAttentionPE(nn.Module):
    def __init__(self, hidden_size, resolution):
        super().__init__()
        self.dense = nn.Linear(4, hidden_size)
