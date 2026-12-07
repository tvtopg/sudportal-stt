# Speech-to-Text
import os
import gigaam
from docx import Document
from diarization import detect_speakers  # Импортируем нашу функцию
from audio_utils import extract_audio

input_video = "test45.mp4"
temp_wav = "temp_audio.wav"
output_docx = "stenogramma.docx"

# 1. Извлекаем чистый WAV из видео
extract_audio(input_video, temp_wav)

# 2. Получаем разметку спикеров (вызываем нашу обертку)
diarization = detect_speakers(temp_wav)

# 3. Загружаем модель распознавания речи (при первом запуске она скачается из интернета)
asr_model = gigaam.load_model("v4_rnnt")
# 4. Расшифровываем аудио
result = asr_model.transcribe_longform(temp_wav)

# 4. Собираем Word-документ
doc = Document()
doc.add_heading("Стенограмма", level=1)

for segment in result["e2e"].segments:
    best_speaker = "Неизвестный спикер"
    max_overlap = 0.0

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        overlap_start = max(segment.start, turn.start)
        overlap_end = min(segment.end, turn.end)
        overlap = max(0.0, overlap_end - overlap_start)

        if overlap > max_overlap:
            max_overlap = overlap
            best_speaker = speaker

    start = gigaam.format_time(segment.start)
    end = gigaam.format_time(segment.end)

    p = doc.add_paragraph()
    runner = p.add_run(f"[{start} - {end}] {best_speaker}: ")
    runner.bold = True
    p.add_run(segment.text)

doc.save(output_docx)
if os.path.exists(temp_wav):
    os.remove(temp_wav)

print(f"Готово! Файл сохранен: {output_docx}")