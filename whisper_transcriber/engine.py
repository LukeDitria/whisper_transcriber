"""Whisper model wrapper (Hugging Face transformers)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE, load_audio
from .config import Settings


@dataclass
class Result:
    text: str
    audio_seconds: float
    elapsed_seconds: float


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Transcriber:
    """Loads the model once; safe to share between web request threads."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = None
        self._pipe = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    def load(self):
        with self._load_lock:
            if self._pipe is not None:
                return
            try:
                self._pipe = self._build_pipeline()
                self.load_error = None
            except Exception as exc:
                self.load_error = str(exc)
                raise

    def _build_pipeline(self):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        from transformers import logging as hf_logging

        hf_logging.set_verbosity_error()

        self.device = pick_device(self.settings.device)
        on_gpu = self.device.startswith("cuda")
        dtype = torch.float16 if on_gpu else torch.float32
        print(f"Loading {self.settings.model} on {self.device}...", flush=True)

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.settings.model,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(self.device)
        processor = AutoProcessor.from_pretrained(self.settings.model)

        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=self.settings.chunk_length_s,
            batch_size=16 if on_gpu else 2,
            torch_dtype=dtype,
            device=self.device,
        )
        print("Model ready.", flush=True)
        return pipe

    def transcribe(self, source, language: str | None = None, task: str = "transcribe") -> Result:
        """``source`` is a file path (any audio/video format) or a 16 kHz float32 array."""
        self.load()
        audio = source if isinstance(source, np.ndarray) else load_audio(source)

        generate_kwargs = {"task": task}
        language = language if language is not None else self.settings.language
        if language:
            generate_kwargs["language"] = language

        start = time.perf_counter()
        with self._run_lock:  # one job at a time on the GPU
            out = self._pipe(
                {"raw": audio, "sampling_rate": SAMPLE_RATE},
                generate_kwargs=generate_kwargs,
            )
        return Result(
            text=out["text"].strip(),
            audio_seconds=audio.size / SAMPLE_RATE,
            elapsed_seconds=time.perf_counter() - start,
        )
