# Person detector comparison: YOLOv8n vs YOLO26n

Measured on 2026-12-16 with `scripts/evaluate_detectors.py`.
Results hold **for this room and these conditions**: a small, single-room test set.

## Test set
- 281 frames (1 fps) from two videos of one room: *bright* (190 frames) and *dim* (91 frames).
  The *dim* video is only slightly darker, not a real low-light test.
- 393 person boxes, 35 frames with nobody in them.
- Pre-labeled by RT-DETR-x (a different architecture), every frame corrected by hand,
  following [labeling_rules.md](labeling_rules.md).
- Frames are 1920×1080; the live stream is 1280×720. YOLO resizes both to 640, so accuracy
  should carry over (speed does not, see the speed test).

## Two levels of accuracy
- **Model level:** mAP from `model.val()`, averaged over all confidence thresholds.
- **Room level:** the live `PersonDetector` at its 0.4 threshold, per frame. This is what
  the state machine sees. "Room seen empty" means people were present but no box came out;
  "empty room seen occupied" means a box came out in a frame with nobody in it.

## Results (all 281 frames)

| | YOLOv8n | YOLO26n |
|---|---:|---:|
| mAP@0.5 | 0.949 | **0.964** |
| mAP@0.5:0.95 | 0.886 | **0.903** |
| Precision @ 0.4 | 0.867 | **0.949** |
| Recall @ 0.4 | 0.931 | **0.952** |
| Exact people count | 76.9 % | **89.7 %** |
| Occupied / empty correct | 92.9 % | **96.8 %** |
| Room seen empty (of 246 occupied frames) | 9 | **6** |
| Empty room seen occupied (of 35 empty frames) | 11 (31 %) | **3 (9 %)** |
| Frames over-counted | 47 | **15** |
| Frames under-counted | 18 | **14** |

By lighting:

| | YOLOv8n bright | YOLO26n bright | YOLOv8n dim | YOLO26n dim |
|---|---:|---:|---:|---:|
| mAP@0.5 | 0.928 | 0.946 | 0.987 | 0.990 |
| mAP@0.5:0.95 | 0.848 | 0.872 | 0.959 | 0.956 |
| Precision @ 0.4 | 0.853 | 0.933 | 0.893 | 0.979 |
| Recall @ 0.4 | 0.910 | 0.926 | 0.971 | 1.000 |
| Occupied / empty correct | 93.2 % | 95.3 % | 92.3 % | 100 % |

## What the errors are
- **YOLOv8n sees jackets on chairs as people** (conf 0.44–0.52), and a coat hanging in the
  corridor. This is the costly error for the room: a jacket does not move, so the debounce
  will not filter it, and a booked but empty room would look used, so the ghost booking
  would never be caught. YOLO26n made far fewer of these (3 of 35 empty frames vs 11).
- **Both models miss people far away at the door**, partly hidden by laundry hanging from the
  ceiling (`bright_0024`–`0027`, `0055`). Such people are usually walking in or out; the
  debounce and the dwell time are built for that.
- **Both miss the person crouching behind a jacket** (`bright_0153`–`0155`). RT-DETR missed
  it too.
- YOLO26n's own false alarms include a fist held up to the camera, which the labeling rules
  say not to count.

## Caveats
- The frames come from two short videos, so they are not independent; 281 frames are fewer
  than they look.
- mAP@0.5:0.95 is likely inflated: the ground-truth boxes started as RT-DETR boxes and were
  mostly kept, and tight box agreement is what this metric rewards. mAP@0.5 and the room-level
  numbers depend much less on exact box edges.
- Nobody is sitting at a table in these videos, which is the usual pose in a meeting room.

## Accuracy verdict (speed still to measure)
**YOLO26n** is more accurate at every level that matters for the room, and is smaller
(2.6 M parameters, 5.5 MB vs 3.2 M, 6.5 MB). Speed, CPU load and VRAM are measured next,
on video matched to the live stream (1280×720, 30 fps).

## Speed, CPU and VRAM

Measured with `scripts/benchmark_detectors.py` on `room_bright` re-encoded like the live
Larix stream (1280×720, 30 fps, H.264 Baseline). The loop mimics `run_room.py`: OpenCV
decodes every frame on the CPU, then `PersonDetector` runs on it. RTX 3050 Ti Laptop (4 GB),
i7-12700H (20 logical cores), PyTorch (no TensorRT), nothing else on the GPU.

| | YOLOv8n | YOLO26n |
|---|---:|---:|
| Detection, mean ms/frame | **10.1** | 15.0 |
| Detection, p95 ms/frame | **20.8** | 27.6 |
| Max FPS (decode + detect) | **92** | 63 |
| Keeps up with a 30 fps stream | yes | yes |
| CPU at 30 fps (cores busy, of 20) | 0.63 | 0.61 |
| CPU at 15 fps | 0.55 | 0.46 |
| GPU memory, whole process | **137 MB** | 197 MB |

Decoding alone (no detection) at 30 fps: 0.8–0.9 ms/frame, about 0.1 core.

What this says:
- **Both are fast enough.** At 30 fps a frame may take 33 ms; even YOLO26n's p95 fits.
  YOLO26n is ~50 % slower in plain PyTorch.
- **Video decoding is cheap at 720p** (0.1 core), so it is not where the CPU goes.
- **CPU load is small** (~0.6 of 20 cores) and does not halve at 15 fps, so it is mostly fixed
  overhead per process rather than per frame.
- **The GPU is busy a large share of the time:** 30 frames × 10–15 ms is 30–45 % of every
  second spent in detection. This competes with the LLM's GPU layers, so it is a better
  suspect for the slow LLM answers than CPU load.
- **VRAM is not the problem:** YOLO uses 0.1–0.2 GB of 4 GB. TensorRT would not free
  meaningful memory for face recognition; Whisper and the LLM are the large users.
- Occupancy does not need 30 detections per second (the debounce is 3 s). Detecting a few
  frames per second would cut GPU time several times over.

## Effect on the LLM's answers

`scripts/llm_latency_under_load.py`: models loaded as in `run_room.py --converse`
(YOLO26n, Whisper turbo, then gemma4-abl-text, of which 2.5 of 6.0 GB fit on the GPU), the
reservation agent asked 24 answers per condition while YOLO runs on 30 fps video in a thread.

| YOLO26n detection | Answer time (median) | p90 | Generation speed |
|---|---:|---:|---:|
| off | 2.37 s | 2.54 s | 12.7 tok/s |
| every frame (30/s) | 2.65 s | 2.92 s | 11.2 tok/s |
| 5 per second | **2.29 s** | 2.54 s | 13.0 tok/s |
| off again (drift check) | 2.27 s | 2.36 s | 13.1 tok/s |

Detecting every frame slows the answer by ~0.3 s (~12 %); at 5 per second the slowdown is
gone. Most of the answer time is the LLM itself: 60 % of gemma runs on the CPU because it does
not fit in 4 GB.

## YOLO26n: PyTorch vs TensorRT

TensorRT 11.5 engines built for this GPU at the stream's input size (384×640).
TensorRT 11 dropped the FP16 builder flag; instead of NVIDIA ModelOpt (~500 MB, and it
changes shared packages), the ONNX graph was converted to FP16 with `onnxconverter-common`
(inputs/outputs kept FP32) and built with Ultralytics' `onnx2engine`.

| YOLO26n | PyTorch | TensorRT FP32 | TensorRT FP16 |
|---|---:|---:|---:|
| Detection, mean ms (flat out) | 13.7 | 6.5 | **3.9** |
| Detection, p95 ms | 22.1 | 9.9 | **4.6** |
| Max FPS (decode + detect) | 68 | 132 | **215** |
| At 5 detections/s: time per detection | 36.6 ms | 30.0 ms | **17.5 ms** |
| At 5 detections/s: share of time detecting | 18 % | 15 % | **9 %** |
| At 5 detections/s: CPU (cores) | 0.29 | 0.24 | **0.19** |
| GPU memory, whole process | 197 MB | 271 MB | 203 MB |
| Room level: occupied/empty correct | 96.8 % | 96.8 % | 96.8 % |
| Precision / recall @ 0.4 | 0.949 / 0.952 | 0.949 / 0.952 | 0.952 / 0.952 |

- **Accuracy does not change:** room-level results are identical; boxes differ by ≤1 px.
- **Flat out, FP16 is 3.5× faster.** At the live 5 detections per second the gain is
  smaller (2×), because a single detection after an idle gap is slow on any format
  (likely the GPU clocking down between calls).
- **No memory saving:** the TensorRT runtime costs about what the smaller weights save.
- Engines only run on this GPU model with this TensorRT version; they are rebuilt, not copied.
