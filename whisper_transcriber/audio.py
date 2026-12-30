"""Audio loading (any audio/video format via ffmpeg) and microphone recording."""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000  # what Whisper expects


def ffmpeg_exe() -> str:
    """Prefer a system ffmpeg; fall back to the binary bundled with imageio-ffmpeg
    (which ships for Windows/macOS/Linux, so no separate install is needed)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "ffmpeg not found. Install it or run `pip install imageio-ffmpeg`."
        ) from exc


def load_audio(path: str | Path) -> np.ndarray:
    """Decode any audio or video file to mono float32 at 16 kHz."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    cmd = [
        ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Could not decode {path.name}: {err or 'ffmpeg failed'}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"{path.name} contains no audio")
    return audio


def save_wav(audio: np.ndarray, path: str | Path, sample_rate: int = SAMPLE_RATE) -> Path:
    path = Path(path)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def record_until_enter() -> np.ndarray | None:
    """Record from the default microphone. Enter starts, Enter stops.

    Uses the terminal rather than a global keyboard hook, so it works the same
    on Windows, Linux and macOS (and over SSH)."""
    import sounddevice as sd

    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        if status:
            print(f"  [audio] {status}")
        chunks.append(indata[:, 0].copy())

    input("Press Enter to start recording...")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input("* Recording... press Enter to stop.")
    if not chunks:
        print("No audio recorded.")
        return None
    audio = np.concatenate(chunks)
    print(f"* Recorded {audio.size / SAMPLE_RATE:.1f}s")
    return audio
