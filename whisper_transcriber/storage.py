"""Saving/listing transcripts and loading prompt templates."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def safe_stem(name: str | None, default: str = "recording") -> str:
    stem = Path(name).stem if name else ""
    stem = re.sub(r"[^\w\-. ]+", "_", stem).strip(" ._")
    return stem or default


def next_transcript_path(output_dir: Path, source_name: str | None) -> Path:
    """<source>_transcription_<n>.txt, matching the original naming scheme."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base = safe_stem(source_name)
    n = 1
    while (output_dir / f"{base}_transcription_{n}.txt").exists():
        n += 1
    return output_dir / f"{base}_transcription_{n}.txt"


def new_recording_path(recordings_dir: Path, ext: str = "wav") -> Path:
    """recordings/recording_YYYYmmdd-HHMMSS.<ext> (suffixed if two land in the same second)."""
    recordings_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    ext = ext.lstrip(".") or "wav"
    path = recordings_dir / f"recording_{stamp}.{ext}"
    n = 2
    while path.exists():
        path = recordings_dir / f"recording_{stamp}_{n}.{ext}"
        n += 1
    return path


def save_transcript(output_dir: Path, source_name: str | None, text: str) -> Path:
    path = next_transcript_path(output_dir, source_name)
    path.write_text(text, encoding="utf-8")
    return path


def list_transcripts(output_dir: Path) -> list[dict]:
    if not output_dir.exists():
        return []
    items = []
    for p in output_dir.glob("*.txt"):
        st = p.stat()
        items.append({
            "name": p.name,
            "size": st.st_size,
            "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        })
    return sorted(items, key=lambda i: i["modified"], reverse=True)


def resolve_inside(directory: Path, name: str) -> Path | None:
    """Return directory/name only if it stays inside directory (no path traversal)."""
    directory = directory.resolve()
    path = (directory / name).resolve()
    if path.parent != directory or not path.is_file():
        return None
    return path


def list_prompts(prompts_dir: Path) -> list[dict]:
    if not prompts_dir.exists():
        return []
    return [
        {
            "name": p.stem,
            "title": p.stem.replace("_", " ").capitalize(),
            "text": p.read_text(encoding="utf-8").strip(),
        }
        for p in sorted(prompts_dir.glob("*.txt"))
    ]
