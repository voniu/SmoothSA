import torch
import torch.nn as nn
import torch.nn.functional as F

class SlotAttention(nn.Module):
    def __init__(
        self,
        num_iterations: int,
        num_slots: int,
        slot_size: int,
        mlp_hidden_size: int,
        epsilon: float = 1e-8,
    ):
        super().__init__()
        self.num_iterations = num_iterations
        self.num_slots = num_slots
        self.slot_size = slot_size
        self.mlp_hidden_size = mlp_hidden_size
        self.epsilon = epsilon

        # Normalization layers
        self.norm_inputs = nn.LayerNorm(slot_size)
        self.norm_slots = nn.LayerNorm(slot_size)
        self.norm_mlp = nn.LayerNorm(slot_size)

        # GS params
        self.slots_mu = nn.Parameter(torch.randn(1, 1, slot_size))
        self.slots_sigma = nn.Parameter(torch.randn(1, 1, slot_size))

        ## Xavier initialization
        nn.init.xavier_uniform_(self.slots_mu)
        nn.init.xavier_uniform_(self.slots_sigma)

        self.project_q = nn.Linear(slot_size, slot_size, bias=False)
        self.project_k = nn.Linear(slot_size, slot_size, bias=False)
        self.project_v = nn.Linear(slot_size, slot_size, bias=False)

        self.gru = nn.GRUCell(slot_size, slot_size)

        self.mlp = nn.Sequential(
            nn.Linear(slot_size, mlp_hidden_size),
            nn.ReLU(),
            nn.Linear(mlp_hidden_size, slot_size),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs shape: (batch_size, num_inputs, input_dim)
        b, i, d = inputs.shape
        inputs = self.norm_inputs(inputs)

        k = self.project_k(inputs)
        v = self.project_v(inputs)

        # Slots ~ Gaussian distribution
        slots = self.slots_mu + torch.exp(self.slots_sigma) * torch.randn(b, self.num_slots, self.slot_size, device=inputs.device)

        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slots(slots)

            # TensorFlow version:
            # q = self.project_q(slots)  # Shape: [batch_size, num_slots, slot_size].
            # q *= self.slot_size ** -0.5  # Normalization. 
            # PyTorch version:
            q = self.project_q(slots)
            q = q * (self.slot_size ** -0.5)

            # attn_logits shape: (batch_size, num_inputs, num_slots)
            attn_logits = torch.einsum('bid,bsd->bis', k, q)
            attn = F.softmax(attn_logits, dim=-1)

            attn = attn + self.epsilon # epsilon 防除零
            attn = attn / attn.sum(dim=-2, keepdim=True)

            updates = torch.einsum('bis,bid->bsd', attn, v)
            slots = self.gru(
                updates.reshape(-1, self.slot_size),
                slots_prev.reshape(-1, self.slot_size)
            )
            # 维度还原
            slots = slots.reshape(b, self.num_slots, self.slot_size)
            # MLP
            slots = slots + self.mlp(self.norm_mlp(slots))

        return slots