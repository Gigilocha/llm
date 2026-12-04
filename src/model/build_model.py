from src.model.transformer import Transformer
from src.common.config import ExperimentConfig


def build_model(config: ExperimentConfig) -> Transformer:
    """
    Собирает модель Transformer из конфига.
    
    Разбирает вложенную структуру config.model и передает примитивные
    типы (int, float, bool) в конструктор модели, сохраняя модуль 
    src/model полностью независимым от конфигов проекта.
    """
    # Для удобства вынесем подконфиги в короткие переменные
    m = config.model.model       # ModelParams
    a = config.model.attention   # AttentionConfig
    l = config.model.mlp         # MLPConfig

    return Transformer(
        vocab_size=m.vocab_size,
        num_layers=m.num_layers,
        hidden_size=m.hidden_size,
        head_dim=a.head_dim,
        num_heads=a.num_heads,
        num_kv_heads=a.num_kv_heads,
        use_qk_norm=a.use_qk_norm,
        qk_norm_eps=a.qk_norm_eps,
        rope_theta=a.rope_theta,
        max_position_embeddings=m.max_position_embeddings,
        intermediate_size=l.intermediate_size,
        norm_eps=m.norm_eps,
        tie_word_embeddings=m.tie_word_embeddings
    )