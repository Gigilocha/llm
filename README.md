# Пайплайн обучения LLM

## Цель

-

---

## Входные / выходные данные 

-

---

## 📁 Структура проекта
### Дерево логики проекта
```
project_root/
│
├── configs/                          # ⚙️ Конфиги (Pydantic + YAML)
│   ├── model_config.yaml             # Архитектура модели
│   ├── training_config.yaml          # Гиперпараметры обучения
│   └── monitoring_config.yaml        # Настройки мониторинга (логирование, MLflow, ETA)
│
├── inputs/                           # 📥 Входные данные
│   ├── datasets/
│   │   ├── pt/{train,val}/           # Pre-training: data.bin + index.parquet
│   │   ├── sft/{train,val}/          # Supervised Fine-Tuning
│   │   └── rlft/{train,val}/         # Reinforcement Learning Fine-Tuning
│   └── tokenizer/                    # Токенизатор
│
├── scripts/                          # 🚀 Точки входа (CLI)
│   ├── run_pt.py
│   ├── run_sft.py
│   └── run_rlft.py
│
├── src/
│   ├── common/                       # 🧩 Общая инфраструктура
│   │   ├── monitoring/               # 📊 Мониторинг (см. ниже)
│   │   ├── config.py                 # Загрузка конфигов
│   │   ├── device.py                 # Выбор устройства (CPU/GPU/MPS)
│   │   └── paths.py                  # Пути проекта
│   │
│   ├── dataset/
│   │   └── dataloader.py             # Загрузка бинарных данных + индексов
│   │
│   ├── model/                        # 🧠 Архитектура модели
│   │   ├── transformer.py            # Главная модель
│   │   ├── transformer_block.py      # Один блок (Attention + MLP)
│   │   ├── attention.py              # Multi-Head Attention
│   │   ├── mlp.py                    # Feed-Forward
│   │   └── build_model.py            # Фабрика модели
│   │
│   └── training/                     # 🎓 Обучение
│       ├── PT/                       # Pre-training (свой loop, если нужно)
│       ├── SFT/                      # SFT
│       ├── RLFT/                     # RLFT (PPO/DPO/KTO)
│       ├── loop.py                   # Общий тренировочный цикл
│       ├── checkpoint.py             # Сохранение/загрузка чекпоинтов
│       ├── optimizer.py              # AdamW + fused
│       └── lr_schedule.py            # Cosine + warmup
│
├── outputs/                          # 📤 Результаты (создаётся автоматически)
│   ├── checkpoints/{pt,sft,rlft}/    # checkpoint_N.pt
│   ├── manifests/{pt,sft,rlft}.json  # Сводка по стадии + skip-маркер
│   ├── logs/{pt,sft,rlft}.log        # Логи (console + file)
│   ├── mlflow/mlruns/                # MLflow tracking
│   └── final/
│       ├── model/                    # Готовая модель + tokenizer
│       └── manifest.json             # Итоговое описание обучения
│
├── tests/                            # 🧪 Тесты
├── .env                              # Переменные окружения
├── .gitignore
├── pyproject.toml
└── README.md
```

### Дерево директорий входных/выходных данных
```
project_root/
│
├── inputs/                              # 📥 ВХОДНЫЕ ДАННЫЕ
│   ├── datasets/
│   │   ├── pt/                          # Данные для pretraining
│   │   │   ├── train/
│   │   │   |   ├── data.bin             # Плоский бинарный файл данных
│   │   │   |   └── index.parquet        # Файл индексов документов внутри бинарного файла
|   |   |   └── val/
|   |   |       ├── data.bin
|   |   |       └── index.parquet
│   │   ├── sft/                         # Данные для SFT
│   │   │   ├── train/
│   │   │   |   ├── data.bin
│   │   │   |   └── index.parquet
|   |   |   └── val/
|   |   |       ├── data.bin
|   |   |       └── index.parquet
│   │   └── rlft/                        # Данные для RLFT
│   │   │   ├── train/
│   │   │   |   ├── data.bin
│   │   │   |   └── index.parquet
|   |   |   └── val/
|   |   |       ├── data.bin
|   |   |       └── index.parquet
│   │
│   └── tokenizer/                       # Токенизатор
│       ├── tokenizer.json
│       └── tokenizer_config.json
│
└── outputs/                             # 📤 ВЫХОДНЫЕ ДАННЫЕ
    │
    ├── checkpoints/                     # 💾 Чекпоинты обучения
    │   ├── pt/
    │   │   ├── checkpoint_100.pt
    │   │   ├── checkpoint_500.pt
    │   │   └── checkpoint_1000.pt           
    │   ├── sft/
    │   │   ├── checkpoint_50.pt
    │   │   └── checkpoint_100.pt
    │   └── rlft/
    │       └── checkpoint_10.pt
    │
    ├── manifests/                       # 📋 Манифесты стадий (используются так-же и для идемпотентности, пишутся при завершении стадии)
    │   ├── pt.json
    │   ├── sft.json
    │   └── rlft.json
    │
    ├── logs/                            # 📝 Логи обучения
    │   ├── pt/
    |   |   ├── 2026-12-04_10-30-00.log  # Отдельные логи запусков по дате
    |   |   └── 2026-12-05_14-00-00.log
    │   ├── sft_train.log
    │   └── rlft_train.log
    │
    ├── mlflow/                          # 📊 MLflow tracking
    │   └── mlruns/
    │       └── ...
    │
    └── final/                           # 🎯 Финальная модель
        ├── model/
        │   ├── config.json
        │   ├── pytorch_model.bin
        │   └── tokenizer.json
        └── manifest.json
```

---

## Мониторинг 

Мониторинг построен по паттерну Observer (Publisher-Subscriber): тренировочный цикл публикует события, а независимые sinks их потребляют. Это убирает дублирование кода и позволяет добавлять новые потребители без изменения цикла обучения.

```
┌─────────────────────────────────────────────────────────────────┐
│                     TRAINING LOOP                               │
│                                                                 │
│   bus.log_step(step, weight=tokens,                             │
│       train/loss=loss, train/lr=lr,                             │
│       **probe_gradients(model),                                 │
│       **probe_memory(),                                         │
│       **step_timer.tick(tokens))                                │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │   MetricsBus   │  ← раздача + изоляция ошибок
                    └───────┬────────┘
                            │
        ┌───────────────────┼───────────────────┬──────────────────┐
        ▼                   ▼                   ▼                  ▼
┌───────────────┐  ┌────────────────┐  ┌─────────────────┐  ┌──────────────┐
│ ConsoleSink   │  │  MLflowSink    │  │ ManifestSink    │  │ ProgressSink │
│ (консоль+файл)│  │ (графики)      │  │ (сводка в конце)│  │ (tqdm+ETA)   │
└───────────────┘  └────────────────┘  └─────────────────┘  └──────────────┘
```

### Файлы мониторинга
```
src/common/monitoring/
│
├── schema.py              # StepEvent, EvalEvent, StageContext — контракты данных
├── aggregators.py         # Sum, Mean, Max, Min, Last + MetricAccumulator
├── bus.py                 # MetricsBus — раздача событий по sinks
├── timing.py              # StageTimer (resume-aware), StepTimer (EMA + ETA)
├── probes.py              # probe_gradients(), probe_memory() — чистые функции
├── logger.py              # настройка logging (StreamHandler + RotatingFileHandler)
├── idempotence.py         # skip по манифесту, resume по чекпоинту
│
├── sinks/
│   ├── base.py            # интерфейс MetricsSink
│   ├── console.py         # → logging (консоль + файл), троттлинг по шагам
│   ├── mlflow_sink.py     # → mlflow.log_metrics / params / artifacts
│   ├── manifest_sink.py   # → MetricAccumulator → сводка стадии
│   └── progress.py        # → tqdm + ETA по токенам
│
└── manifest/
    ├── base.py            # BaseStageManifest (общие поля)
    ├── pt.py              # PTManifest (context_length, warmup_steps, ...)
    ├── sft.py             # SFTManifest (num_epochs, packing_enabled, ...)
    ├── rlft.py            # RLFTManifest (algorithm, kl_coeff, reward, ...)
    ├── final.py           # FinalManifest + StageSummary
    ├── manager.py         # ManifestCollector (сбор метрик в памяти)
    └── writer.py          # атомарная запись JSON (tmp → rename)
```

### Запуск mlflow
```
uv run mlflow ui --backend-store-uri sqlite:///E:/AI_project/llm/outputs/mlflow/mlflow.db
```