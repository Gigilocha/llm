import logging
import math
import time
from pathlib import Path
from torch.utils.data import DataLoader
import torch
import numpy as np
import mlflow

from src.common.config import get_config
from src.common.device import resolve_device, get_device_info
from src.model.build_model import build_model
from src.train.optimizer import build_optimizer
from src.train.checkpoint import save_checkpoint, load_checkpoint, find_latest_checkpoint
from src.train.pt_train.train_step import train_step
from src.train.pt_train.eval_step import eval_step
from src.train.loop import run_training_loop
from src.dataloader.pt_dataloader import PackedLLMDataset


def setup_mlflow(env, config, run_name, stage="pt"):
    """Простая инициализация MLflow."""
    db_path = (env.mlflow_dir / "mlflow.db").resolve()   # E:\AI_project\llm\outputs\mlflow\mlflow.db
    db_path.parent.mkdir(parents=True, exist_ok=True)    # sqlite не создаёт папки сам

    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    # → sqlite:///E:/AI_project/llm/outputs/mlflow/mlflow.db

    mlflow.start_run(run_name=run_name)
    mlflow.set_tags({"stage": stage})
    mlflow.log_params({
        "hidden_size": config.model.model.hidden_size,
        "num_layers": config.model.model.num_layers,
        "vocab_size": config.model.model.vocab_size,
        "max_len": config.training.pt.max_len,
        "batch_size": config.training.pt.batch_size,
        "learning_rate": config.training.pt.learning_rate,
        "muon_learning_rate": config.training.pt.muon_learning_rate,
    })


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logger = logging.getLogger(__name__)
    
    config = get_config()
    env = config.env
    device = resolve_device()
    logger.info(f"Device: {get_device_info(device)}")

    # 1. Модель
    model = build_model(config)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {total_params / 1e6:.2f}M parameters")

    # 2. Оптимизатор
    optimizer = build_optimizer(
        model,
        adamw_lr=config.training.pt.learning_rate,
        adamw_weight_decay=config.training.pt.weight_decay,
        muon_lr=config.training.pt.muon_learning_rate,
        muon_weight_decay=config.training.pt.muon_weight_decay,
        muon_momentum=config.training.pt.muon_momentum,
    )

    # 3. Даталоадеры
    train_ds = PackedLLMDataset(
        bin_path=env.pt_dataset_dir / "train" / "data.bin",
        parquet_path=env.pt_dataset_dir / "train" / "index.parquet",
        context_length=config.training.pt.max_len,
        dtype=np.int16,
    )
    train_loader = DataLoader(train_ds, batch_size=config.training.pt.batch_size, shuffle=True, num_workers=4)
    
    val_ds = PackedLLMDataset(
        bin_path=env.pt_dataset_dir / "val" / "data.bin",
        parquet_path=env.pt_dataset_dir / "val" / "index.parquet",
        context_length=config.training.pt.max_len,
        dtype=np.int16,
    )
    val_loader = DataLoader(val_ds, batch_size=config.training.pt.batch_size, shuffle=False, num_workers=2)

    # 4. Восстановление
    checkpoint_dir = env.pt_checkpoints_dir
    start_step = 0
    last_ckpt = find_latest_checkpoint(checkpoint_dir)
    if last_ckpt:
        logger.info(f"Resuming from step {last_ckpt}")
        load_checkpoint(checkpoint_dir, last_ckpt, model, optimizer, device)
        start_step = last_ckpt

    # 5. MLflow
    setup_mlflow(env, config, "pt_run")

    # 6. Функции для loop
    data_iter = iter(train_loader)
    def micro_step():
        nonlocal data_iter
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        return train_step(model, batch, config.training.pt.gradient_accumulation_steps)

    def on_step(step, loss, lr, grad_norm, elapsed, metrics):
        if step % 10 == 0:
            tokens_sec = metrics.get("tokens", 0) / elapsed if elapsed > 0 else 0
            logger.info(f"Step {step} | loss={loss:.4f} | lr={lr:.2e} | grad={grad_norm:.2f} | {tokens_sec:.0f} tok/s")
        mlflow.log_metrics({"train_loss": loss, "lr": lr, "grad_norm": grad_norm}, step=step)

    def checkpoint_fn(step, loss):
        save_checkpoint(model, optimizer, step, loss, checkpoint_dir)
        logger.info(f"Checkpoint saved: step {step}")

    def eval_fn(step):
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i > 50:  # ограничим 50 батчами для скорости
                    break
                batch = {k: v.to(device) for k, v in batch.items()}
                total_loss += eval_step(model, batch)
        avg_loss = total_loss / min(len(val_loader), 50)
        perplexity = math.exp(avg_loss)
        logger.info(f"Eval @{step} | val_loss={avg_loss:.4f} | perplexity={perplexity:.2f}")
        mlflow.log_metrics({"val_loss": avg_loss, "perplexity": perplexity}, step=step)
        model.train()

    # 7. Запуск
    logger.info(f"Training from {start_step} to {config.training.pt.max_steps}...")
    run_training_loop(
        start_step=start_step,
        max_steps=config.training.pt.max_steps,
        warmup_steps=config.training.pt.warmup_steps,
        learning_rate=config.training.pt.learning_rate,
        min_learning_rate=config.training.pt.min_learning_rate,
        grad_clip_norm=config.training.pt.grad_clip_norm,
        checkpoint_interval=config.training.pt.checkpoint_interval,
        eval_interval=config.training.pt.eval_interval,
        grad_accum_steps=config.training.pt.gradient_accumulation_steps,
        optimizer=optimizer,
        model_for_clip=model,
        micro_step=micro_step,
        on_step=on_step,
        checkpoint_fn=checkpoint_fn,
        eval_fn=eval_fn,
    )
    
    mlflow.end_run()
    logger.info("Training completed!")


if __name__ == "__main__":
    main()