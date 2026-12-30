"""Command line interface.

    python -m whisper_transcriber                 # interactive menu
    python -m whisper_transcriber file a.mp3 b.mp4
    python -m whisper_transcriber record           # audio kept in recordings/
    python -m whisper_transcriber web             # start the web app
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_settings


def _common(p: argparse.ArgumentParser):
    p.add_argument("--model", help="Hugging Face model id (default: openai/whisper-large-v3)")
    p.add_argument("--device", help="auto, cuda, cuda:1, mps or cpu")
    p.add_argument("--language", help="e.g. en, fr. Default: auto-detect")
    p.add_argument("--translate", action="store_true", help="translate to English instead of transcribing")
    p.add_argument("--output-dir", help="where transcripts are saved")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="whisper-transcriber", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    f = sub.add_parser("file", help="transcribe audio or video files")
    f.add_argument("paths", nargs="+", type=Path)
    _common(f)

    r = sub.add_parser("record", help="record from the microphone and transcribe")
    r.add_argument("--no-save-audio", action="store_true",
                   help="don't keep the recording (default: saved to recordings/)")
    r.add_argument("--recordings-dir", help="where recordings are saved (default: ./recordings)")
    _common(r)

    w = sub.add_parser("web", help="start the web app")
    w.add_argument("--host", help="default 127.0.0.1 (use 0.0.0.0 to allow other devices on the LAN)")
    w.add_argument("--port", type=int, help="default 7860")
    w.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    _common(w)
    return parser


def _settings_from(args):
    return load_settings(
        model=getattr(args, "model", None),
        device=getattr(args, "device", None),
        language=getattr(args, "language", None),
        output_dir=getattr(args, "output_dir", None),
        recordings_dir=getattr(args, "recordings_dir", None),
        host=getattr(args, "host", None),
        port=getattr(args, "port", None),
    )


def _finish(settings, source_name, result):
    from .storage import save_transcript

    path = save_transcript(settings.output_path, source_name, result.text)
    print(f"\n{result.text}\n")
    print(f"Saved to {path}  ({result.audio_seconds:.0f}s of audio in {result.elapsed_seconds:.0f}s)")


def cmd_file(args, settings):
    from .engine import Transcriber

    engine = Transcriber(settings)
    task = "translate" if args.translate else "transcribe"
    failed = 0
    for path in args.paths:
        print(f"\nTranscribing {path}...")
        try:
            _finish(settings, path.name, engine.transcribe(path, task=task))
        except Exception as exc:
            failed += 1
            print(f"  Error: {exc}", file=sys.stderr)
    return 1 if failed else 0


def cmd_record(args, settings):
    from .audio import record_until_enter, save_wav
    from .engine import Transcriber
    from .storage import new_recording_path

    engine = Transcriber(settings)
    engine.load()  # load first so transcription starts as soon as recording stops
    audio = record_until_enter()
    if audio is None:
        return 1
    source_name = "recording"
    if settings.save_recordings and not getattr(args, "no_save_audio", False):
        wav = save_wav(audio, new_recording_path(settings.recordings_path, "wav"))
        source_name = wav.name  # transcript name matches the recording
        print(f"Audio saved to {wav}")
    print("Transcribing...")
    task = "translate" if getattr(args, "translate", False) else "transcribe"
    _finish(settings, source_name, engine.transcribe(audio, task=task))
    return 0


def cmd_web(args, settings):
    from .web.app import run

    run(settings, open_browser=not args.no_browser)
    return 0


def interactive(settings):
    print("\nChoose input type:")
    print("  1. Record audio")
    print("  2. Transcribe an audio or video file")
    print("  3. Start the web app")
    choice = input("Enter your choice (1/2/3): ").strip()
    ns = argparse.Namespace(translate=False, no_save_audio=False, no_browser=False)
    if choice == "1":
        return cmd_record(ns, settings)
    if choice == "2":
        ns.paths = [Path(input("Path to file: ").strip().strip('"').strip("'"))]
        return cmd_file(ns, settings)
    if choice == "3":
        return cmd_web(ns, settings)
    print("Invalid choice.")
    return 1


def main(argv=None):
    args = build_parser().parse_args(argv)
    settings = _settings_from(args)
    try:
        if args.command == "file":
            return cmd_file(args, settings)
        if args.command == "record":
            return cmd_record(args, settings)
        if args.command == "web":
            return cmd_web(args, settings)
        return interactive(settings)
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
