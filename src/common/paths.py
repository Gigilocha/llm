from pathlib import Path

# Корень проекта
PROJECT_ROOT = Path(__file__).parents[2].resolve()

# Константы для имен файлов
CHECKPOINT_PREFIX = "checkpoint_"
CHECKPOINT_SUFFIX = ".pt"
MANIFEST_PREFIX = "manifest_"
MANIFEST_SUFFIX = ".json"


# Функции создания названий файлов
def checkpoint_file_name(checkpoint_index: int) -> str:
    """Название файла чекпоинта (без пути)"""
    return f"{CHECKPOINT_PREFIX}{checkpoint_index}{CHECKPOINT_SUFFIX}"


def manifest_file_name(stage: str) -> str:
    """Название файла манифеста (без пути)"""
    return f"{MANIFEST_PREFIX}{stage}{MANIFEST_SUFFIX}"


# Утилита для создания папок (полезно)
def ensure_dir_exists(path: Path) -> None:
    """Создаёт директорию, если она не существует"""
    path.mkdir(parents=True, exist_ok=True)