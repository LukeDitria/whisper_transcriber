"""Settings loading.

Settings come from (lowest to highest priority):
  1. built-in defaults
  2. ``settings.json`` in the repo root (optional, gitignored; see settings.example.json)
  3. environment variables (WHISPER_MODEL, WHISPER_HF_HOME, WHISPER_OUTPUT_DIR, ...)
  4. explicit overrides passed by the CLI / web app
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = REPO_ROOT / "settings.json"

ENV_VARS = {
    "model": "WHISPER_MODEL",
    "hf_home": "WHISPER_HF_HOME",
    "output_dir": "WHISPER_OUTPUT_DIR",
    "recordings_dir": "WHISPER_RECORDINGS_DIR",
    "prompts_dir": "WHISPER_PROMPTS_DIR",
    "device": "WHISPER_DEVICE",
    "language": "WHISPER_LANGUAGE",
}


@dataclass
class Settings:
    model: str = "openai/whisper-large-v3"
    # Where Hugging Face caches models. Empty = HF default (~/.cache/huggingface).
    hf_home: str = ""
    output_dir: str = str(REPO_ROOT / "transcripts")
    # Microphone recordings (CLI and web) are kept here.
    recordings_dir: str = str(REPO_ROOT / "recordings")
    save_recordings: bool = True
    prompts_dir: str = str(REPO_ROOT / "prompts")
    # "auto", "cuda", "cuda:1", "mps" or "cpu"
    device: str = "auto"
    # Empty = let Whisper detect the language.
    language: str = ""
    chunk_length_s: int = 30
    host: str = "127.0.0.1"
    port: int = 7860

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir).expanduser()

    @property
    def recordings_path(self) -> Path:
        return Path(self.recordings_dir).expanduser()

    @property
    def prompts_path(self) -> Path:
        return Path(self.prompts_dir).expanduser()


def load_settings(**overrides) -> Settings:
    settings = Settings()
    names = {f.name: f.type for f in fields(Settings)}

    def apply(key, value):
        if key not in names or value is None:
            return
        # Empty string means "use the default" for fields that need a value.
        if value == "" and key in ("model", "output_dir", "recordings_dir", "prompts_dir", "device", "host"):
            return
        current = getattr(settings, key)
        if isinstance(current, bool):
            if isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            setattr(settings, key, bool(value))
            return
        if isinstance(current, int) and not isinstance(value, int):
            value = int(value)
        setattr(settings, key, value)

    if SETTINGS_FILE.exists():
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        for key, value in data.items():
            apply(key, value)

    for key, var in ENV_VARS.items():
        if var in os.environ:
            apply(key, os.environ[var])

    for key, value in overrides.items():
        apply(key, value)

    # Must be set before transformers / huggingface_hub are imported.
    if settings.hf_home:
        os.environ["HF_HOME"] = str(Path(settings.hf_home).expanduser())

    return settings
