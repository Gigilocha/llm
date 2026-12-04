import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from dataset.loader_pytorch import PackedLLMDataset

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_bin_and_index(tmp_path):
    """
    Создает фейковые data.bin и index.parquet.
    Документы:
    - doc1: 5 токенов [1, 2, 3, 4, 5]
    - doc2: 3 токена [6, 7, 8]
    - doc3: 4 токена [9, 10, 11, 12]
    Итого 12 токенов.
    """
    bin_path = tmp_path / "data.bin"
    index_path = tmp_path / "index.parquet"

    # 1. Создаем data.bin (int32)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    np.array(tokens, dtype=np.int32).tofile(bin_path)

    # 2. Создаем index.parquet
    data = {
        "doc_id": ["doc1", "doc2", "doc3"],
        "start_offset": [0, 5, 8],
        "length": [5, 3, 4],
        "source": ["s", "s", "s"],
        "language": ["ru", "ru", "ru"],
    }
    df = pd.DataFrame(data)
    df.to_parquet(index_path)

    return bin_path, index_path


def test_dataset_length(fake_bin_and_index):
    bin_path, index_path = fake_bin_and_index
    # 12 токенов, окно 4 -> 3 окна
    ds = PackedLLMDataset(bin_path, index_path, context_length=4, dtype=np.int32)
    assert len(ds) == 3


def test_dataset_input_ids(fake_bin_and_index):
    bin_path, index_path = fake_bin_and_index
    ds = PackedLLMDataset(bin_path, index_path, context_length=4, dtype=np.int32)
    
    # Окно 0: [1, 2, 3, 4]
    item = ds[0]
    assert item["input_ids"].tolist() == [1, 2, 3, 4]
    
    # Окно 1: [5, 6, 7, 8]
    item = ds[1]
    assert item["input_ids"].tolist() == [5, 6, 7, 8]
    
    # Окно 2: [9, 10, 11, 12]
    item = ds[2]
    assert item["input_ids"].tolist() == [9, 10, 11, 12]


def test_dataset_labels_shift(fake_bin_and_index):
    bin_path, index_path = fake_bin_and_index
    ds = PackedLLMDataset(bin_path, index_path, context_length=4, dtype=np.int32)
    
    # Окно 0: input [1, 2, 3, 4]
    # labels должно быть [2, 3, 4, -100]
    item = ds[0]
    assert item["labels"].tolist() == [2, 3, 4, -100]


def test_dataset_document_ids(fake_bin_and_index):
    bin_path, index_path = fake_bin_and_index
    ds = PackedLLMDataset(bin_path, index_path, context_length=4, dtype=np.int32)
    
    # Окно 0: [1, 2, 3, 4] — все из doc1 (id=0)
    item = ds[0]
    assert item["document_ids"].tolist() == [0, 0, 0, 0]
    
    # Окно 1: [5, 6, 7, 8] — 5 из doc1 (id=0), 6,7,8 из doc2 (id=1)
    item = ds[1]
    assert item["document_ids"].tolist() == [0, 1, 1, 1]
    
    # Окно 2: [9, 10, 11, 12] — все из doc3 (id=2)
    item = ds[2]
    assert item["document_ids"].tolist() == [2, 2, 2, 2]


def test_dataset_labels_masked_at_doc_start(fake_bin_and_index):
    bin_path, index_path = fake_bin_and_index
    ds = PackedLLMDataset(bin_path, index_path, context_length=4, dtype=np.int32)
    
    # Окно 1: [5, 6, 7, 8]
    # input:  [5, 6, 7, 8]
    # labels: [6, 7, 8, -100] (сдвиг влево)
    # Но токен 5 — это конец doc1, а токен 6 — начало doc2.
    # Мы должны замаскировать первый токен нового документа.
    # Значит, labels[1] (который предсказывает токен 6) должен быть -100.
    item = ds[1]
    labels = item["labels"].tolist()
    # labels[0] = 6 (предсказываем 6 на основе 5 — это ок, это внутри doc1)
    # labels[1] = -100 (предсказываем 7 на основе 6 — но 6 это начало doc2, нельзя)
    # labels[2] = 8 (предсказываем 8 на основе 7 — внутри doc2)
    # labels[3] = -100 (последний)
    assert labels[0] == 6
    assert labels[1] == -100  # <--- замаскирован
    assert labels[2] == 8
    assert labels[3] == -100