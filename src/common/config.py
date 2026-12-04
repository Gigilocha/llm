from pathlib import Path
from functools import lru_cache
from typing import Literal
import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from src.common.paths import PROJECT_ROOT  


# Настройки из .env
class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra='ignore'
    )
    
    # Директории входных данных
    inputs_dir: Path
    datasets_dir: Path
    pt_dataset_dir: Path
    sft_dataset_dir: Path
    rlft_dataset_dir: Path
    tokenizer_dir: Path
    
    # Директории выходных данных
    outputs_dir: Path
    logs_dir: Path
    mlflow_dir: Path
    checkpoints_dir: Path
    pt_checkpoints_dir: Path
    sft_checkpoints_dir: Path
    rlft_checkpoints_dir: Path
    manifests_dir: Path
    final_dir: Path
    
    # Директория конфигов
    configs_dir: Path 


# Модель
class ModelParams(BaseModel):
    """Параметры модели"""
    hidden_size: int
    num_layers: int
    vocab_size: int
    max_position_embeddings: int
    norm_eps: float
    tie_word_embeddings: bool


class AttentionConfig(BaseModel):
    """Конфигурация внимания"""
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    use_qk_norm: bool
    qk_norm_eps: float


class MLPConfig(BaseModel):
    """Конфигурация MLP"""
    intermediate_size: int


class ModelConfig(BaseModel):
    """Итоговый конфиг модели"""
    model: ModelParams
    attention: AttentionConfig
    mlp: MLPConfig


# Обучение
class PTConfig(BaseModel):
    """Конфигурация Pre-Training"""
    max_len: int
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    learning_rate: float
    warmup_steps: int
    min_learning_rate: float
    grad_clip_norm: float
    weight_decay: float
    eval_interval: int
    checkpoint_interval: int
    muon_learning_rate: float = 0.02
    muon_weight_decay: float = 0.0
    muon_momentum: float = 0.95


class SFTConfig(BaseModel):
    """Конфигурация SFT"""
    max_len: int
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    learning_rate: float
    warmup_steps: int
    min_learning_rate: float
    grad_clip_norm: float
    weight_decay: float
    eval_interval: int
    checkpoint_interval: int
    muon_learning_rate: float = 0.02
    muon_weight_decay: float = 0.0
    muon_momentum: float = 0.95


class RLFTConfig(BaseModel):
    """Конфигурация RLFT"""
    max_len: int
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    learning_rate: float
    warmup_steps: int
    min_learning_rate: float
    grad_clip_norm: float
    weight_decay: float
    eval_interval: int
    checkpoint_interval: int
    beta: float = 0.1
    muon_learning_rate: float = 0.003
    muon_weight_decay: float = 0.0
    muon_momentum: float = 0.95


class TrainingConfig(BaseModel):
    """Итоговый конфиг обучения"""
    pt: PTConfig
    sft: SFTConfig
    rlft: RLFTConfig


# Общий конфиг
class ExperimentConfig(BaseModel):
    """Общий конфиг эксперимента"""
    env: EnvSettings
    model: ModelConfig
    training: TrainingConfig


# Загрузка конфигов
def _load_yaml(env: EnvSettings, filename: str) -> dict:
    """Загружает YAML из директории конфигов"""
    path = PROJECT_ROOT / env.configs_dir / filename
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache
def get_env_settings() -> EnvSettings:
    """Получает настройки окружения (кешируется)"""
    return EnvSettings()


@lru_cache
def get_config() -> ExperimentConfig:
    """Загружает полный конфиг эксперимента"""
    env = get_env_settings()
    
    # Загружаем YAML
    model_yaml = _load_yaml(env, "model_config.yaml")
    training_yaml = _load_yaml(env, "training_config.yaml")
    
    return ExperimentConfig(
        env=env,
        model=ModelConfig(**model_yaml),
        training=TrainingConfig(**training_yaml),
    )