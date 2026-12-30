# Whisper Transcriber

Local speech-to-text with OpenAI's Whisper (`openai/whisper-large-v3` by default), running entirely on your own machine. It works on **Windows, Linux and macOS**, and you can use it from a small **web app** or from the **command line**.

- Record from your microphone, or transcribe any audio/video file (mp3, wav, m4a, mp4, mkv, webm, …)
- Auto-detects the language, or you pick one. It can also translate speech to English.
- Transcripts are saved to `transcripts/` and listed in the web app's history. Microphone recordings are kept separately in `recordings/`.
- The web app's **prompt templates** (`prompts/*.txt`) can be prepended to a transcript in one click, ready to paste into an LLM.

No separate ffmpeg install is needed: a bundled copy comes with `imageio-ffmpeg`, and a system ffmpeg is used instead if one is found.

## Requirements

- Python 3.10+
- An NVIDIA GPU is strongly recommended. `whisper-large-v3` needs about 4 GB of VRAM in fp16. CPU works but is slow; on a CPU, use a smaller model such as `openai/whisper-small`.

## Setup

### Windows

```bat
git clone https://github.com/LukeDitria/whisper_transcriber.git
cd whisper_transcriber
setup.bat
```

`setup.bat` creates `.venv` and installs everything. If it finds an NVIDIA GPU it installs the CUDA build of PyTorch, because the default PyPI wheel on Windows is CPU-only.

### Linux / macOS

```bash
git clone https://github.com/LukeDitria/whisper_transcriber.git
cd whisper_transcriber
./setup.sh
```

On Linux, `sounddevice` needs PortAudio for CLI recording: `sudo apt install libportaudio2`. Browser recording in the web app doesn't need it.

### Manual install

```bash
python -m venv .venv
# activate: .venv\Scripts\activate (Windows)  or  source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # Windows + NVIDIA only
pip install -e .
```

## Web app

```bash
run_web.bat          # Windows
./run_web.sh         # Linux / macOS
# or: python -m whisper_transcriber web
```

This opens <http://localhost:7860>. The model loads in the background, and the status pill in the header turns green when it's ready. Then:

1. Click the red button to record, and click it again to stop. Or drop an audio/video file onto the page.
2. Edit the transcript if you need to, then **Copy**, **Download .txt**, or pick a prompt and use **Copy with prompt**.
3. Past transcripts are in the **History** panel.

To use it from another device on your network, run `python -m whisper_transcriber web --host 0.0.0.0`. File upload works from other devices. Browsers only allow microphone recording on `localhost` or HTTPS, though, so record on the host machine itself.

## Command line

```bash
python -m whisper_transcriber                      # interactive menu
python -m whisper_transcriber file talk.mp4 notes.m4a
python -m whisper_transcriber record               # Enter to start, Enter to stop
python -m whisper_transcriber record --no-save-audio   # don't keep the .wav
python -m whisper_transcriber file call.mp3 --language fr --translate
```

After `pip install -e .`, you can run the same commands as `whisper-transcriber ...`.

Common options: `--model`, `--device` (`auto`/`cuda`/`cpu`/`mps`), `--language`, `--translate`, `--output-dir`.

## Configuration

Copy `settings.example.json` to `settings.json`. This file is gitignored, so it's per-machine. Any field you leave out or set to `""` uses the default:

| Key | Default | Notes |
|---|---|---|
| `model` | `openai/whisper-large-v3` | Any Hugging Face Whisper model, e.g. `openai/whisper-large-v3-turbo` for speed |
| `hf_home` | HF default (`~/.cache/huggingface`) | Where models are downloaded and cached. Point it at a big drive. |
| `output_dir` | `./transcripts` | Transcript `.txt` files |
| `recordings_dir` | `./recordings` | Mic recordings from the CLI and web app, named `recording_YYYYmmdd-HHMMSS.*` |
| `save_recordings` | `true` | Set `false` to discard recordings after transcribing |
| `prompts_dir` | `./prompts` | |
| `device` | `auto` | |
| `language` | auto-detect | ISO code such as `en` |
| `host` / `port` | `127.0.0.1` / `7860` | Web app |

Environment variables override the file: `WHISPER_MODEL`, `WHISPER_HF_HOME`, `WHISPER_OUTPUT_DIR`, `WHISPER_RECORDINGS_DIR`, `WHISPER_PROMPTS_DIR`, `WHISPER_DEVICE`, `WHISPER_LANGUAGE`. CLI flags override both.

## Prompt templates

Each `prompts/*.txt` file shows up in the web app's prompt dropdown. To add your own, drop in a new `.txt` file and reload the page.

## Project layout

```
whisper_transcriber/
  config.py      settings (defaults → settings.json → env → CLI)
  audio.py       ffmpeg decoding to 16 kHz mono, mic recording
  engine.py      Whisper model / pipeline
  storage.py     transcript files, prompt templates
  cli.py         command line
  web/           Flask app + static front-end
prompts/         prompt templates
transcripts/     transcript output (gitignored)
recordings/      saved mic recordings (gitignored)
```
