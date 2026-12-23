# 👻 Ghost Meeting

An edge-AI agent that frees up **ghost bookings**: meeting rooms that are reserved but never used.

A camera watches the room and compares what it sees with the room's calendar:

- **Booked but empty:** after 10 minutes, the organizer gets a Slack message with "I'm coming" / "Cancel" buttons. If they cancel or don't answer, the room is released in Google Calendar.
- **Occupied but not booked:** once someone has stayed for a short while (so people just passing by are ignored), the room asks out loud, in Turkish, *"Odayı sizin adınıza rezerve edeyim mi?"*, understands the spoken answer and books the room.

Everything runs on a local GPU (a 4 GB laptop card), so video and audio never leave the machine.

## Status

Work in progress. Working end to end today:

- ✅ Person detection over RTSP, room state machine, Google Calendar + Slack integration
- ✅ Spoken booking dialogue: TTS → VAD → speech-to-text → local LLM → calendar, tested live
- ✅ Person detector chosen by measurement on a hand-labeled test set, running as a TensorRT FP16 engine

Face recognition: people who registered (with explicit consent, through Slack) are recognised as they walk in, asked by name, and the room is booked for them. Others are asked for a name. Tried live with one registered person: recognised, asked by name, booked, and reached on Slack when the room stayed empty.

Planned after that: forgotten-item detection with a VLM, Docker + dashboard.

## How it works

```
camera → MediaMTX (RTSP) → YOLO person detection ─┐
Google Calendar ──────────────────────────────────┼─► state machine ─► Slack DM / spoken question / release room
Slack button clicks ──────────────────────────────┘
```

- All rules live in a small state machine in `core/`. It has no I/O, so every rule is unit tested.
- Calendar, Slack and voice sit behind simple interfaces (ports & adapters), each with a mock for tests.
- The LLM is only used where language is involved, never for the core decisions.

### Person detection: why YOLO26n + TensorRT

The first prototype used YOLOv8n without ever comparing it. To choose with numbers, 281 frames
from two videos of the room were pre-labeled by RT-DETR-x (a different architecture, so the
labels do not inherit YOLO's mistakes) and corrected by hand in Label Studio (393 person boxes,
35 empty frames).

| | YOLOv8n | YOLO26n |
|---|---:|---:|
| mAP@0.5 | 0.949 | **0.964** |
| Precision / recall @ 0.4 | 0.867 / 0.931 | **0.949 / 0.952** |
| Empty room seen occupied (of 35) | 11 | **3** |

The costly error is the last row: YOLOv8n took jackets on chairs for people. A jacket does not
move, so the debounce cannot filter it, and a ghost booking would never be caught.

Speed is measured on video matched to the live stream (1280×720, 30 fps):

- **5 detections per second are enough** (the occupancy debounce is 3 s). Every frame is still
  read, but YOLO runs 5 times a second; detecting every frame slowed the LLM's answers by ~0.3 s.
- **TensorRT FP16** makes detection 3.5× faster flat out (13.7 → 3.9 ms) and 2× faster at 5/s,
  with the same room-level accuracy. It saves no GPU memory (YOLO uses ~0.2 GB of 4 GB).

All tables and caveats (small single-room set, nobody seated): [docs/detector_comparison.md](docs/detector_comparison.md).
Labeling rules: [docs/labeling_rules.md](docs/labeling_rules.md).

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
- **Whisper and the LLM are warmed up with real calls at start-up**, so the first answer is not the slow one: Whisper prepares its GPU code on the first call, and Ollama caches the system prompt after the first real question.
- **Every conversation is recorded locally** (`data/dialogues/<time>/trace.json` + WAV): what was heard, Whisper's scores, the LLM's raw answer, the calendar result.

`scripts/try_agent.py` scores an Ollama model on a fixed answer key (48 sentences, including real speech-to-text mistakes and side talk).

**Stack:** Python 3.11, YOLO26n (Ultralytics) on TensorRT FP16, OpenCV, MediaMTX, Slack Bolt, Google Calendar API, Piper TTS, silero-vad (ONNX), faster-whisper (large-v3-turbo), Ollama, InsightFace (`buffalo_l`; its pretrained weights are for non-commercial use only).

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

- **Person detector:** put `yolo26n.pt` (Ultralytics release) in `models/`. For the TensorRT engine, install `pip install tensorrt-cu12 onnx onnxslim onnxconverter-common` and run `python scripts/export_trt.py` (~2 min). An engine only runs on the GPU and TensorRT version it was built with, so build it on each machine. Without it the detector falls back to `models/yolo26n.pt` with a warning.

On WSL2, faster-whisper may not find `libcublas.so.12`: add torch's `site-packages/nvidia/cublas/lib` and `nvidia/cudnn/lib` to `LD_LIBRARY_PATH` (e.g. with `conda env config vars set`).

Start an RTSP stream (e.g. MediaMTX + a phone app like Moblin), then:

```bash
python scripts/run_room.py --scenario 1    # fake calendar: booked meeting, nobody shows up
python scripts/run_room.py --scenario 2 --voice    # someone sits in a free room
python scripts/run_room.py --google --slack <MEMBER_ID>    # real integrations
python scripts/run_room.py <rtsp url> --google --converse --audio-from-stream    # full spoken dialogue
```

`--converse` listens through the computer's microphone, or with `--audio-from-stream` through the stream's sound track (the phone's microphone); it first checks that the stream has a sound track at all.

Detection runs 5 times a second by default; change it with `--detect-fps N`, and the model with `--model PATH`.

With `--google` the real waiting times apply: 10 minutes before the organizer is asked, 2 minutes in a free room before the question. Shorten them for a demo with `--tolerance-seconds N` and `--dwell-seconds N`.

The real integrations need Slack tokens in `.env` (`SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`) and a Google OAuth client in `secrets/credentials.json` (log in once with `scripts/google_login.py`).

**Face registration:** add the slash commands `/kayit` and `/verilerimi-sil` to the Slack app, then run `python scripts/run_registration.py` (`run_room.py --slack` already includes it; run only one of them). After consenting in Slack, people record their face with their phone or laptop on a page this computer serves at `https://<its address>:8443`; they must be on the same Wi-Fi and accept the self-signed certificate. Only the face vector is stored, in `data/people.db`. On WSL2 with mirrored networking, allow the port once in an administrator PowerShell:

```powershell
New-NetFirewallHyperVRule -Name GhostMeetingRegistration -DisplayName "Ghost Meeting registration" -Direction Inbound -VMCreatorId "{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}" -Protocol TCP -LocalPorts 8443 -RemoteAddresses LocalSubnet -Action Allow
```

## Privacy

Video and audio are processed only locally. Spoken answers to the booking question are kept on the local disk for debugging. A face vector is stored only with explicit consent. See [PRIVACY.md](PRIVACY.md).
