import torch
import torch.nn as nn
from src.model.mlp import SwiGLU
from src.model.attention import Attention
from src.model.transformer_block import TransformerBlock
from torch.nn.attention.flex_attention import create_block_mask, BlockMask

_create_block_mask = torch.compile(create_block_mask)


class Transformer(nn.Module):
    """
    Полный трансформер с поддержкой FlexAttention для packed данных.
    
    Маска строится ОДИН раз в forward() и переиспользуется на всех слоях.
    """
    
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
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
        tie_word_embeddings: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads  # ← сохраняем для create_block_mask
        
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=hidden_size,
                head_dim=head_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                use_qk_norm=use_qk_norm,
                qk_norm_eps=qk_norm_eps,
                rope_theta=rope_theta,
                max_position_embeddings=max_position_embeddings,
                intermediate_size=intermediate_size,
                norm_eps=norm_eps,
            )
            for _ in range(num_layers)
        ])
        
        self.final_norm = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        if tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight
    
    def forward(
        self,
        input_ids: torch.Tensor,
        document_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [batch, seq_len]
            document_ids: [batch, seq_len] — ID документов для packed PT
            attention_mask: [batch, seq_len] — bool padding mask для SFT
        
        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        B, T = input_ids.shape
        
        # Строим маску один раз
        block_mask = None
        
        if document_ids is not None:
            # FlexAttention для packed данных
            def mask_mod(b, h, q_idx, kv_idx):
                is_causal = q_idx >= kv_idx
                is_same_doc = document_ids[b, q_idx] == document_ids[b, kv_idx]
                return is_causal & is_same_doc
            
            block_mask = _create_block_mask(mask_mod, B, self.num_heads, T, T, device=input_ids.device)
        
        elif attention_mask is not None:
            # FlexAttention для padding (разная длина в батче)
            def mask_mod(b, h, q_idx, kv_idx):
                is_causal = q_idx >= kv_idx
                is_valid_q = attention_mask[b, q_idx] == 1
                is_valid_kv = attention_mask[b, kv_idx] == 1
                return is_causal & is_valid_q & is_valid_kv
            
            block_mask = _create_block_mask(mask_mod, B, self.num_heads, T, T, device=input_ids.device)
        
        # Embedding
        x = self.embedding(input_ids)
        
        # Блоки
        for block in self.transformer_blocks:
            x = block(x, block_mask=block_mask)
        
        # Norm + head
        x = self.final_norm(x)
        logits = self.lm_head(x)
        
        return logits