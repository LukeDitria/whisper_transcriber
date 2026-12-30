"""Small local web app: record in the browser or upload a file, get a transcript."""
from __future__ import annotations

import tempfile
import threading
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from ..config import Settings
from ..engine import Transcriber
from ..storage import (list_prompts, list_transcripts, new_recording_path, resolve_inside,
                       save_transcript)

LANGUAGES = {
    "": "Auto-detect", "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "ja": "Japanese", "zh": "Chinese",
    "ko": "Korean", "hi": "Hindi", "ar": "Arabic", "ru": "Russian",
}


def create_app(settings: Settings, engine: Transcriber | None = None) -> Flask:
    app = Flask(__name__)
    engine = engine or Transcriber(settings)
    out_dir = settings.output_path

    @app.get("/")
    def index():
        return render_template("index.html", languages=LANGUAGES, model=settings.model)

    @app.get("/api/status")
    def status():
        return jsonify(loaded=engine.loaded, device=engine.device,
                       model=settings.model, error=engine.load_error)

    @app.post("/api/transcribe")
    def transcribe():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify(error="No file uploaded"), 400
        source_name = request.form.get("name") or upload.filename
        language = request.form.get("language", "")
        task = "translate" if request.form.get("task") == "translate" else "transcribe"
        is_recording = request.form.get("kind") == "recording"
        suffix = Path(upload.filename).suffix or ".bin"

        if is_recording and settings.save_recordings:
            # Browser mic recordings are kept in recordings/, named by timestamp.
            audio_path = new_recording_path(settings.recordings_path, suffix)
            upload.save(audio_path)
            source_name, keep = audio_path.name, True
        else:
            # Uploaded files already exist on the user's disk: use a temp copy.
            # delete=False + manual unlink: Windows can't reopen an open NamedTemporaryFile.
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            upload.save(tmp)
            tmp.close()
            audio_path, keep = Path(tmp.name), False

        try:
            result = engine.transcribe(audio_path, language=language, task=task)
        except Exception as exc:
            return jsonify(error=str(exc).replace(audio_path.name, upload.filename)), 500
        finally:
            if not keep:
                audio_path.unlink(missing_ok=True)

        path = save_transcript(out_dir, source_name, result.text)
        return jsonify(text=result.text, saved_as=path.name,
                       recording=audio_path.name if keep else None,
                       audio_seconds=round(result.audio_seconds, 1),
                       elapsed_seconds=round(result.elapsed_seconds, 1))

    @app.get("/api/transcripts")
    def transcripts():
        return jsonify(list_transcripts(out_dir))

    @app.get("/api/transcripts/<name>")
    def transcript(name):
        path = resolve_inside(out_dir, name)
        if path is None:
            abort(404)
        if request.args.get("download"):
            return send_file(path, as_attachment=True, download_name=path.name)
        return jsonify(name=path.name, text=path.read_text(encoding="utf-8"))

    @app.get("/api/prompts")
    def prompts():
        return jsonify(list_prompts(settings.prompts_path))

    return app


def run(settings: Settings, open_browser: bool = True):
    engine = Transcriber(settings)
    app = create_app(settings, engine)

    # Load the model in the background so the page is usable immediately.
    def warm():
        try:
            engine.load()
        except Exception as exc:
            print(f"Model failed to load: {exc}")
    threading.Thread(target=warm, daemon=True).start()

    shown_host = "localhost" if settings.host in ("127.0.0.1", "0.0.0.0") else settings.host
    url = f"http://{shown_host}:{settings.port}"
    print(f"\nWhisper Transcriber running at {url}  (Ctrl+C to stop)\n")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=settings.host, port=settings.port, threaded=True, debug=False)
