import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, BlockMask

# Компилируем один раз на уровне модуля — все слои переиспользуют одну обёртку
_flex_attention = torch.compile(flex_attention)


# ────────────────────────────────────────────────────────────────────────────
# RoPE
# ────────────────────────────────────────────────────────────────────────────
def theta_i(head_dim: int, rope_theta: float) -> torch.Tensor:
    i = torch.arange(0, head_dim, 2).float()
    return rope_theta ** (-i / head_dim)


def rope_matrix(seq_len: int, theta_i: torch.Tensor) -> torch.Tensor:
    m = torch.arange(seq_len).float()
    return torch.outer(m, theta_i)


def cos_sin(rotation_angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return rotation_angle.cos(), rotation_angle.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    
    rotated_x1 = x1 * cos - x2 * sin
    rotated_x2 = x1 * sin + x2 * cos
    
    return torch.cat([rotated_x1, rotated_x2], dim=-1)


# ────────────────────────────────────────────────────────────────────────────
# Attention
# ────────────────────────────────────────────────────────────────────────────
class Attention(nn.Module):
    """
    Механизм внимания с GQA, RoPE и QK norm.
    
    Поддерживает три режима:
    1. block_mask (BlockMask) — FlexAttention для packed данных или padding
    2. is_causal=True — обычное causal внимание (инференс)
    """
    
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
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        
        self.q_layer = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_layer = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_layer = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.output_layer = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        
        if use_qk_norm:
            self.q_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
            self.k_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        
        thetas = theta_i(head_dim, rope_theta)
        angles = rope_matrix(max_position_embeddings, thetas)
        cos, sin = cos_sin(angles)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
    
    def forward(
        self,
        x: torch.Tensor,
        block_mask: BlockMask | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, hidden_size]
            block_mask: BlockMask объект от create_block_mask() (FlexAttention)
                       или None (тогда используется is_causal=True)
        
        Returns:
            [batch, seq_len, hidden_size]
        """
        B, T, C = x.shape
        
        q = self.q_layer(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_layer(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_layer(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        q = self.q_norm(q)
        k = self.k_norm(k)
        
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        
        repeats = self.num_heads // self.num_kv_heads
        k = torch.repeat_interleave(k, repeats, dim=1)
        v = torch.repeat_interleave(v, repeats, dim=1)
        
        if block_mask is not None:
            # FlexAttention (packed или padding)
            attn_output = _flex_attention(q, k, v, block_mask=block_mask)
        else:
            # Обычное causal (инференс)
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_layer(attn_output)