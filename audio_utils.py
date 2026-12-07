import subprocess


def extract_audio(video_path: str, wav_path: str) -> None:
    """Извлекает из видео чистый WAV: 16 кГц, моно (требование пайплайна)."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-ar",
            "16000",  # 16 кГц
            "-ac",
            "1",  # моно
            wav_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
