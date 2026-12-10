# 👻 Ghost Meeting

An edge-AI agent that frees up **ghost bookings**: meeting rooms that are reserved but never used.

A camera watches the room and compares what it sees with the room's calendar:

- **Booked but empty:** after 10 minutes, the organizer gets a Slack message with "I'm coming" / "Cancel" buttons. If they cancel or don't answer, the room is released in Google Calendar.
- **Occupied but not booked:** the system asks out loud, in Turkish, whether it should book the room for them.

Everything runs on a local GPU, so video and audio never leave the machine.

## Status

- ✅ Person detection over RTSP, room state machine, Google Calendar + Slack integration
- ✅ Turkish text-to-speech (Piper)
- 🔄 Listening to the answer: VAD → speech-to-text → LLM agent that makes the booking
- Planned: face recognition, forgotten-item detection with a VLM, Docker + dashboard

## How it works

```
camera → MediaMTX (RTSP) → YOLO person detection ─┐
Google Calendar ──────────────────────────────────┼─► state machine ─► Slack DM / spoken question / release room
Slack button clicks ──────────────────────────────┘
```

- All rules live in a small state machine in `core/`. It has no I/O, so every rule is unit tested.
- Calendar, Slack and voice sit behind simple interfaces (ports & adapters), each with a mock for tests.
- An LLM will only be used where language is involved, not for the core decisions.

**Stack:** Python 3.11, YOLOv8 (Ultralytics), OpenCV, MediaMTX, Slack Bolt, Google Calendar API, Piper TTS. Planned: silero-vad, faster-whisper, Ollama (Qwen), InsightFace.

## Quick start

```bash
conda create -n ghost-meeting python=3.11 && conda activate ghost-meeting
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
pytest
```

Start an RTSP stream at `rtsp://localhost:8554/room1` (e.g. MediaMTX + ffmpeg), then:

```bash
python scripts/run_room.py --scenario 1    # fake calendar: booked meeting, nobody shows up
python scripts/run_room.py --scenario 2 --voice    # someone sits in a free room
python scripts/run_room.py --google --slack <MEMBER_ID> --organizer <email>    # real integrations
```

The real integrations need Slack tokens in `.env` (`SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`) and a Google OAuth client in `secrets/credentials.json` (log in once with `scripts/google_login.py`). The Turkish Piper voice (`tr_TR-dfki-medium`) goes in `models/tts/`.

## Privacy

Video and audio are processed only locally. Face data will be stored only with explicit consent. See [PRIVACY.md](PRIVACY.md).
