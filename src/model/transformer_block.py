import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import BlockMask
from src.model.mlp import SwiGLU
from src.model.attention import Attention


class TransformerBlock(nn.Module):
    """Один блок трансформера: RMSNorm → Attention → RMSNorm → MLP"""
    
    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        use_qk_norm: bool,
        qk_norm_eps: float,
        rope_theta: float,
        max_position_embeddings: int,
        intermediate_size: int,
        norm_eps: float,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attention = Attention(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            use_qk_norm=use_qk_norm,
            qk_norm_eps=qk_norm_eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_position_embeddings,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.mlp = SwiGLU(hidden_size, intermediate_size)
    
    def forward(
        self,
        x: torch.Tensor,
        block_mask: BlockMask | None = None,
    ) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), block_mask=block_mask)
        x = x + self.mlp(self.norm2(x))
        return x