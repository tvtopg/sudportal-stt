"""Общие функции для сборки стенограммы и сравнения моделей."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from docx import Document


COMPARISON_FIELDS = [
    "run_at",
    "model",
    "source",
    "language",
    "audio_duration_sec",
    "diarization_time_sec",
    "asr_time_sec",
    "real_time_factor",
    "num_segments",
    "num_characters",
    "num_speakers",
    "output_docx",
]


def format_time(seconds: float) -> str:
    """Форматирует секунды так же, как gigaam.format_time (ЧЧ:ММ:СС:сс)."""
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remainder = seconds % 60
    full_seconds = int(remainder)
    centiseconds = int((remainder - full_seconds) * 100)

    if hours > 0:
        return f"{hours:02}:{minutes:02}:{full_seconds:02}:{centiseconds:02}"
    return f"{minutes:02}:{full_seconds:02}:{centiseconds:02}"


def _field(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item[name]
    return getattr(item, name)


def normalize_segments(segments: Iterable[Any]) -> list[dict[str, Any]]:
    """Приводит сегменты GigaAM/Whisper/faster-whisper к единому виду."""
    normalized: list[dict[str, Any]] = []
    for item in segments:
        try:
            start = float(_field(item, "start"))
            end = float(_field(item, "end"))
            text = str(_field(item, "text") or "").strip()
        except (AttributeError, KeyError, TypeError, ValueError):
            continue

        if not text:
            continue
        if end < start:
            start, end = end, start

        normalized.append({"start": start, "end": end, "text": text})

    normalized.sort(key=lambda segment: (segment["start"], segment["end"]))
    return normalized


def _normalize_turns(turns: Iterable[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in turns:
        if isinstance(item, Mapping):
            start = float(item["start"])
            end = float(item["end"])
            speaker = str(item["speaker"])
        else:
            start, end, speaker = item
            start = float(start)
            end = float(end)
            speaker = str(speaker)

        if end < start:
            start, end = end, start
        normalized.append({"start": start, "end": end, "speaker": speaker})

    normalized.sort(key=lambda turn: (turn["start"], turn["end"]))
    return normalized


def annotation_to_turns(diarization_data: Any) -> list[dict[str, Any]]:
    """Преобразует результат pyannote (DiarizeOutput/Annotation) в список реплик."""
    annotation = getattr(diarization_data, "speaker_diarization", diarization_data)

    if hasattr(annotation, "itertracks"):
        return _normalize_turns(
            {"start": turn.start, "end": turn.end, "speaker": speaker}
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        )

    if isinstance(annotation, Iterable) and not isinstance(annotation, (str, bytes)):
        return _normalize_turns(annotation)

    raise TypeError(
        "Не удалось разобрать результат диаризации: ожидался Annotation "
        "или список реплик."
    )


def _best_speaker(
    segment: Mapping[str, Any], turns: Sequence[Mapping[str, Any]]
) -> str:
    best_speaker = "Неизвестный спикер"
    max_overlap = 0.0

    for turn in turns:
        overlap_start = max(segment["start"], turn["start"])
        overlap_end = min(segment["end"], turn["end"])
        overlap = max(0.0, overlap_end - overlap_start)

        if overlap > max_overlap:
            max_overlap = overlap
            best_speaker = turn["speaker"]

    return best_speaker


def build_docx(
    segments: Iterable[Any],
    turns: Iterable[Any],
    output_path: str | Path,
    *,
    title: str = "Стенограмма",
    model_name: str | None = None,
    audio_duration: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    remove_wav: str | Path | None = None,
) -> Path:
    """Собирает DOCX: текст + спикер + таймкоды. Опционально удаляет WAV."""
    normalized_segments = normalize_segments(segments)
    normalized_turns = _normalize_turns(turns)
    output_path = Path(output_path)

    doc = Document()
    heading = f"{title} — {model_name}" if model_name else title
    doc.add_heading(heading, level=1)

    info_parts: list[str] = []
    if model_name:
        info_parts.append(f"Модель: {model_name}")
    if audio_duration is not None:
        info_parts.append(f"Длительность: {format_time(audio_duration)}")
    info_parts.append(f"Сегментов: {len(normalized_segments)}")
    info_parts.append(
        f"Спикеров: {len({turn['speaker'] for turn in normalized_turns})}"
    )
    doc.add_paragraph(" | ".join(info_parts))

    if metadata:
        doc.add_paragraph(
            "; ".join(f"{key}: {value}" for key, value in metadata.items())
        )

    for segment in normalized_segments:
        speaker = _best_speaker(segment, normalized_turns)
        start = format_time(segment["start"])
        end = format_time(segment["end"])

        paragraph = doc.add_paragraph()
        runner = paragraph.add_run(f"[{start} - {end}] {speaker}: ")
        runner.bold = True
        paragraph.add_run(segment["text"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))

    if remove_wav is not None:
        wav_path = Path(remove_wav)
        if wav_path.exists():
            wav_path.unlink()

    print(f"Готово! Файл сохранен: {output_path}")
    return output_path


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def append_comparison_row(
    csv_path: str | Path, row: Mapping[str, Any]
) -> Path:
    """Добавляет строку в общий CSV для сравнения моделей."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    with csv_path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=COMPARISON_FIELDS,
            extrasaction="ignore",
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(dict(row))

    return csv_path
