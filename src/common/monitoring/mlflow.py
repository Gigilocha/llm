import mlflow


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