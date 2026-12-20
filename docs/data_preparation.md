# Data preparation

How the detector test inputs are built from the two phone recordings.
Script: `scripts/prepare_videos.py` (prints every ffmpeg command it runs).

Source videos: `data/room_bright.mov` (190 s) and `data/room_dim.mov` (91 s),
iPhone 13, 1920x1080, ~60 fps, H.264 High, with audio. Both carry a
`rotate=180` tag because the phone recorded upside-down.

## Rotation

ffmpeg applies the rotate tag by default (autorotate), so the outputs below
have the rotation baked into the pixels and carry no rotate tag. Every tool
(OpenCV, Ultralytics, Label Studio) then sees the same upright image, whether
or not it reads the tag.

## Step A: speed-test videos (720p30 Baseline)

```bash
python scripts/prepare_videos.py transcode --out data
```

runs, for each video:

```bash
ffmpeg -y -i data/room_bright.mov -vf scale=1280:720,fps=30 \
  -c:v libx264 -profile:v baseline -preset medium -crf 23 -pix_fmt yuv420p -an \
  data/room_bright_720p30.mp4
```

Why: the live Larix stream is H.264 Baseline, 1280x720, 30 fps. The speed test
(`scripts/benchmark_detectors.py`) must decode the same amount of pixels as in
the real room; 1080p60 would be ~4x more decoding work. Audio is dropped
(`-an`) because the detector benchmark does not use it.

## Step B: test-set frames (1 fps)

```bash
python scripts/prepare_videos.py frames --out data/testset/images
```

runs, for each video:

```bash
ffmpeg -y -i data/room_bright.mov -vf fps=1 -q:v 2 -start_number 0 \
  data/testset/images/bright_%04d.jpg
```

Output: upright 1920x1080 JPEGs, numbered from 0 (`bright_0000.jpg` ...
`bright_0189.jpg`, `dim_0000.jpg` ... `dim_0090.jpg`; 190 + 91 = 281).
Why 1 fps: at 60 fps neighbouring frames are almost identical, so one frame per
second gives varied images without labelling thousands of near-duplicates.
`-q:v 2` is high JPEG quality (ImageMagick estimates 94).

## Verification (2026-12-20)

Both steps were re-run into a scratch directory with ffmpeg 4.2.7 and compared
with the files made by hand on 2026-12-16:

| Output | Check | Result |
|---|---|---|
| `room_bright_720p30.mp4` | Constrained Baseline, 1280x720, 30 fps, 5695 frames, 189.83 s, no rotate tag, no audio | byte-identical |
| `room_dim_720p30.mp4` | Constrained Baseline, 1280x720, 30 fps, 2731 frames, 91.03 s, no rotate tag, no audio | byte-identical |
| `testset/images/` | 281 files, same names | 281/281 byte-identical (pixel mean abs. difference 0.0) |

So these commands are exactly the ones used originally. Byte-identical output
depends on the same ffmpeg/x264 build (here ffmpeg 4.2.7, x264 core 155); on
another version the files may differ slightly but should look the same.
