# 👻 Ghost Meeting

An edge-AI agent that frees up **ghost bookings**: meeting rooms that are reserved but never used.

A camera watches the room and compares what it sees with the room's calendar:

- **Booked but empty:** the organizer gets a Slack message with "I'm coming" / "Cancel" buttons. If they cancel or don't answer, the room is released in Google Calendar.
- **Occupied but not booked:** the room asks out loud, in Turkish, *"Odayı sizin adınıza rezerve edeyim mi?"* ("Shall I book the room for you?"), understands the spoken answer and books it. People who registered are recognised and asked by name.
- **Meeting over, something left behind** *(in progress)*: a vision-language model (VLM) checks the empty room for forgotten items, and the attendees get a photo.

All AI models run locally on a 4 GB laptop GPU and its CPU, with no cloud AI service.

## Status

Work in progress, last updated on 26 December 2026.

| Part | State |
|---|---|
| Person detection on a live camera stream | ✅ Working |
| Google Calendar and Slack integration | ✅ Working |
| Spoken booking dialogue in Turkish | ✅ Working, tested live |
| Face recognition, with consent given through Slack | ✅ Working, tested live |
| **Forgotten-item detection with a VLM** | 🚧 **In progress:** [test plan and success criteria](docs/lost_items_test.md) are written, the test photos are next |
| Demo video | Planned |
| Dashboard and Docker | Planned |

## How it works

```
camera → MediaMTX (RTSP) → YOLO person detection ─┐
Google Calendar ──────────────────────────────────┼─► state machine ─► Slack message / spoken question / release room
Slack button clicks ──────────────────────────────┘
```

- **Rules make the decisions.** They live in a small state machine with no I/O, so every rule is unit tested.
- **The LLM only handles language.** It turns a spoken answer into a small JSON form; code checks the form and makes the booking.
- **Integrations are replaceable.** Calendar, Slack and voice sit behind simple interfaces, each with a mock for tests.

## Built with

| Job | Tool |
|---|---|
| Person detection | YOLO26n on TensorRT FP16 |
| Face recognition | InsightFace `buffalo_l` (its weights are for non-commercial use only) |
| Speech to text | silero-vad + faster-whisper (large-v3-turbo) |
| Understanding the answer | Gemma, running locally on Ollama |
| Text to speech | Piper (Turkish voice) |
| Forgotten items (in progress) | Gemma 3 4B as the first VLM to test |
| Integrations | Google Calendar API, Slack Bolt |
| Video | MediaMTX, OpenCV, a phone as the camera |

Python 3.11, developed on WSL2 with an RTX 3050 Ti Laptop GPU (4 GB).

## Choices made by measuring

The person detector was chosen on 281 hand-checked frames of the room:

| | YOLOv8n | YOLO26n |
|---|---:|---:|
| mAP@0.5 | 0.947 | **0.965** |
| Precision / recall | 0.870 / 0.929 | **0.954 / 0.952** |
| Empty room seen as occupied (of 33 frames) | 10 | **1** |

The last row matters most: YOLOv8n took jackets on chairs for people, which would hide a ghost booking. TensorRT then made detection 3.5× faster (13.7 → 3.9 ms). It is a small test set from a single room, so these numbers do not promise the same result elsewhere.

## Try it

```bash
conda create -n ghost-meeting python=3.11 && conda activate ghost-meeting
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
pytest
```

Running it on a camera also needs the models and a video stream: see [docs/setup.md](docs/setup.md).

## More detail

- [Setup and all run options](docs/setup.md)
- [How the spoken dialogue was designed](docs/dialogue.md)
- [Detector comparison: all tables and caveats](docs/detector_comparison.md)
- [Forgotten-item test plan](docs/lost_items_test.md)

## Privacy

Video and audio are processed only on the local machine. Spoken answers to the booking question are kept on its disk for debugging. A face vector is stored only with explicit consent and can be deleted from Slack at any time. See [PRIVACY.md](PRIVACY.md).
