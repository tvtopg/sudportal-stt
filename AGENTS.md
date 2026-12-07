# AGENTS.md (sudportal-stt)

This is a small Windows/Python STT + speaker diarization pipeline (no package manager beyond `pip`, no test/lint/typecheck tooling configured).

## Stack / runtime (verified)
- Python 3.13.x (repo `.venv` reports Python 3.13.7). Dependencies pinned in `requirements.txt`.
- Core libs used by code: `gigaam` (from git), `pyannote.audio==4.1.1`, `torch`/`torchaudio`, `soundfile`, `python-docx`, plus `ffmpeg` via `subprocess`. Colab notebooks additionally use `openai-whisper` and `faster-whisper`.
- OS assumption in docs/scripts/comments: Windows (`win32`). Commands below are PowerShell-oriented.

## Setup (exact, observed)
- Create/activate venv (example):
  - `python -m venv .venv`
  - `.\.venv\Scripts\Activate.ps1`
- Install deps:
  - `pip install -r requirements.txt`
- External binary required: `ffmpeg` must be available on `PATH` (used by `main.py` / notebook to extract WAV).

## How to run (real entrypoints)
- Script entrypoint: `main.py`
  - Edits/hardcoded paths in `main.py`: `input_video="test45.mp4"`, `temp_wav="temp_audio.wav"`, `output_docx="stenogramma.docx"`.
  - Flow: `ffmpeg` -> 16kHz mono WAV -> diarization via `diarization.detect_speakers(temp_wav)` -> ASR via `gigaam.load_model("v4_rnnt")` (`asr_model.transcribe_longform`) -> writes `stenogramma.docx`, deletes `temp_wav`.
  - Run (from repo root, venv activated): `python main.py`
- Notebook: `gigaam_v4_rnnt.ipynb` mirrors the same flow (cells for device check, extraction, diarization, ASR, DOCX build). Colab-oriented comparison notebooks: `whisper_large_v3.ipynb`, `faster_whisper_large_v3.ipynb`, `compare_results.ipynb`; models are pre-downloaded by `download_diarization.ipynb`. No repo task runner is defined.

## Diarization behavior (important gotchas)
- `diarization.py` sets env vars **before** importing `pyannote.audio`:
  - `HF_HOME` defaults to the project-local `models/huggingface` (or `DIARIZATION_CACHE_DIR` if set)
  - `HF_HUB_OFFLINE=1` by default via `setdefault` (Colab download notebook sets it to `0`)
- It loads pipeline via `Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", cache_dir=...)`, caches the pipeline in-process (singleton), and moves it to CUDA when available.
- Audio is read with `soundfile` and passed as a waveform dict to avoid `torchcodec` issues (see comments in `diarization.py`).
- `download_diarization.ipynb` populates the local HF cache under `models/huggingface` (plus Whisper/faster-whisper/GigaAM caches). It contains an HF token in plain text **by owner request** and is git-ignored; do not publish it or commit it.
- Local cache artifacts exist under `models/huggingface/...` (commonly untracked). Do not assume network access is allowed at runtime because `HF_HUB_OFFLINE=1` is set by default in `diarization.py`.

## Files/ignores (repo-specific)
- `.gitignore` ignores: `.venv/`, `__pycache__/`, `.env`, `models/`, `results/`, temporary WAV/DOCX files, and `download_diarization.ipynb` (contains the local HF token). `diarization.py` is tracked now. Be careful with local edits to ignored files.
- No `README.md` in repo root (none found). No CI workflows, no linters/formatters/typecheckers configured.

## Editing guidance
- If you change audio pipeline steps, keep the exact constraints: output WAV must be 16kHz mono for the current flow (`ffmpeg -ar 16000 -ac 1`).
- Prefer editing `main.py` for the CLI/script path; `gigaam_v4_rnnt.ipynb` is a parallel copy of logic—update both only if the user asks.
- Do not commit Hugging Face tokens. The owner explicitly keeps a token in the local `download_diarization.ipynb`; that file must stay in `.gitignore` and must not be published.