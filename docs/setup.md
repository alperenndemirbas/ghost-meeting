# Setup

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
