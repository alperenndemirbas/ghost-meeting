# 👻 Ghost Meeting

An edge-AI agent that frees up **ghost bookings**: meeting rooms that are reserved but never used.

A camera watches the room and compares what it sees with the room's calendar:

- **Booked but empty:** after 10 minutes, the organizer gets a Slack message with "I'm coming" / "Cancel" buttons. If they cancel or don't answer, the room is released in Google Calendar.
- **Occupied but not booked:** once someone has stayed for a short while (so people just passing by are ignored), the room asks out loud, in Turkish, *"Odayı sizin adınıza rezerve edeyim mi?"*, understands the spoken answer and books the room.

Everything runs on a local GPU (a 4 GB laptop card), so video and audio never leave the machine.

## Status

- ✅ Person detection over RTSP, room state machine, Google Calendar + Slack integration
- ✅ Spoken booking dialogue: TTS → VAD → speech-to-text → local LLM → calendar, tested live
- Planned: face recognition, forgotten-item detection with a VLM, Docker + dashboard

## How it works

```
camera → MediaMTX (RTSP) → YOLO person detection ─┐
Google Calendar ──────────────────────────────────┼─► state machine ─► Slack DM / spoken question / release room
Slack button clicks ──────────────────────────────┘
```

- All rules live in a small state machine in `core/`. It has no I/O, so every rule is unit tested.
- Calendar, Slack and voice sit behind simple interfaces (ports & adapters), each with a mock for tests.
- The LLM is only used where language is involved, never for the core decisions.

### The spoken dialogue

```
Piper says the question → beep → silero-vad cuts out the answer → Whisper turbo writes it down
→ gemma (Ollama) fills a JSON form → code checks it → Google Calendar → Piper confirms
→ beep → "hayır, iptal et" cancels the booking
```

Design choices, each one made after measuring on recorded answers:

- **Structured output, not tool calling.** The LLM's job is a one-step classification (reserve / decline / ask again + minutes). Ollama's `format` takes a JSON schema, so the model cannot answer in any other shape. With tool calling the model sometimes wrote the call as plain text.
- **The LLM only fills the form; code makes the booking.** Unknown answers, impossible durations and failures all become "ask again". Bookings are capped at 4 hours and shortened before the next meeting.
- **Filtering Whisper's made-up text.** Whisper writes *something* even for a cough. Segments are dropped when Whisper is unsure of its words, or when they are one of its known YouTube-subtitle lines ("Altyazı M.K."), which it writes from pure noise with high confidence.
- **The wording is part of the design.** People repeat the question's verb, and *"ayır"* was heard as *"hayır"*, so the question says *"rezerve"*. A beep marks when to speak, and every booking can be taken back with *"hayır, iptal et"*, because no prompt rule catches every side conversation with a "yes" in it.
- **Every conversation is recorded locally** (`data/dialogues/<time>/trace.json` + WAV): what was heard, Whisper's scores, the LLM's raw answer, the calendar result.

`scripts/try_agent.py` scores an Ollama model on a fixed answer key (48 sentences, including real speech-to-text mistakes and side talk).

**Stack:** Python 3.11, YOLOv8 (Ultralytics), OpenCV, MediaMTX, Slack Bolt, Google Calendar API, Piper TTS, silero-vad (ONNX), faster-whisper (large-v3-turbo), Ollama. Planned: InsightFace.

## Quick start

```bash
conda create -n ghost-meeting python=3.11 && conda activate ghost-meeting
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
pytest
```

Models (not in the repo):

- **Piper voice** `tr_TR-dfki-medium` (`.onnx` + `.onnx.json`) → `models/tts/`
- **silero-vad** `silero_vad.onnx` from the [silero-vad repo](https://github.com/snakers4/silero-vad) → `models/`
- **Whisper large-v3-turbo** is downloaded by faster-whisper on first use (1.6 GB). If the download hangs, set `HF_HUB_DISABLE_XET=1`.
- **Ollama** with a Gemma model, chosen with `--llm-model`. The default, `gemma4-abl-text`, is a local model name (an abliterated 7.5B Gemma 4); with another model, check it first with `scripts/try_agent.py`

On WSL2, faster-whisper may not find `libcublas.so.12`: add torch's `site-packages/nvidia/cublas/lib` and `nvidia/cudnn/lib` to `LD_LIBRARY_PATH` (e.g. with `conda env config vars set`).

Start an RTSP stream (e.g. MediaMTX + a phone app like Larix), then:

```bash
python scripts/run_room.py --scenario 1    # fake calendar: booked meeting, nobody shows up
python scripts/run_room.py --scenario 2 --voice    # someone sits in a free room
python scripts/run_room.py --google --slack <MEMBER_ID> --organizer <email>    # real integrations
python scripts/run_room.py <rtsp url> --google --converse --audio-from-stream    # full spoken dialogue
```

`--converse` listens through the computer's microphone, or with `--audio-from-stream` through the stream's sound track (the phone's microphone); it first checks that the stream has a sound track at all.

With `--google` the real waiting times apply: 10 minutes before the organizer is asked, 2 minutes in a free room before the question. Shorten them for a demo with `--tolerance-seconds N` and `--dwell-seconds N`.

The real integrations need Slack tokens in `.env` (`SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`) and a Google OAuth client in `secrets/credentials.json` (log in once with `scripts/google_login.py`).

## Privacy

Video and audio are processed only locally. Spoken answers to the booking question are kept on the local disk for debugging. Face data will be stored only with explicit consent. See [PRIVACY.md](PRIVACY.md).
