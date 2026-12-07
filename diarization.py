import gc
import os
from pathlib import Path

# Путь к кэшу можно переопределить через DIARIZATION_CACHE_DIR (удобно в Colab).
_PROJECT_DIR = Path(__file__).resolve().parent
_DEFAULT_CACHE_DIR = _PROJECT_DIR / "models" / "huggingface"
_CACHE_DIR = (
    Path(os.environ.get("DIARIZATION_CACHE_DIR", _DEFAULT_CACHE_DIR))
    .expanduser()
    .resolve()
)

# Переменные окружения ВАЖНО задать ДО импорта pyannote.audio.
os.environ.setdefault("HF_HOME", str(_CACHE_DIR))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import soundfile as sf
from pyannote.audio import Pipeline

# Переменная для кэширования модели в памяти (паттерн Singleton)
_pipeline = None


def get_diarization_pipeline() -> Pipeline:
    """Загружает и возвращает модель диаризации (с кэшированием в RAM)."""
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=os.environ.get("HF_TOKEN"),
            cache_dir=str(_CACHE_DIR),
        )
        if _pipeline is None:
            raise RuntimeError("Не удалось загрузить pipeline диаризации.")

        # Явно переносим на GPU, если она доступна: pyannote сам этого не делает.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _pipeline.to(device)
    return _pipeline


def release_diarization_pipeline() -> None:
    """Освобождает pipeline и GPU-память перед загрузкой ASR-модели."""
    global _pipeline
    _pipeline = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect_speakers(audio_path: str):
    """Читает WAV через soundfile в память и передает в pyannote в обход torchcodec."""
    pipeline = get_diarization_pipeline()

    # Читаем аудио в numpy-массив и превращаем в PyTorch-тензор
    data, sample_rate = sf.read(audio_path, dtype="float32")
    waveform = torch.from_numpy(data)

    # Приводим размерность к (channels, time), как требует pyannote
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.T

    # Передаем готовый тензор вместо пути к файлу — torchcodec больше не вызывается
    return pipeline({"waveform": waveform, "sample_rate": sample_rate})
