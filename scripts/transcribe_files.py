"""Try a Whisper model on saved WAV files:
python scripts/transcribe_files.py [--model large-v3-turbo] [--device cuda] [files...]

With no files given, transcribes everything in data/utterances/. Prints the
text, how long it took and Whisper's no-speech probability for each file,
plus how much GPU memory the model took. The model is downloaded from
Hugging Face into ~/.cache/huggingface/ on first use.
"""

import argparse
import subprocess
import time
from pathlib import Path

from faster_whisper import WhisperModel


def gpu_memory_used_mb() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(out.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    files = args.files or sorted(Path("data/utterances").glob("*.wav"))

    before = gpu_memory_used_mb()
    started = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type="int8")
    print(f"Loaded {args.model} on {args.device} in {time.perf_counter() - started:.1f} s")

    for path in files:
        started = time.perf_counter()
        segments, info = model.transcribe(str(path), language="tr", beam_size=5)
        segments = list(segments)  # transcription actually runs here (lazy generator)
        took = time.perf_counter() - started
        text = " ".join(s.text.strip() for s in segments)
        no_speech = max((s.no_speech_prob for s in segments), default=1.0)
        print(f"\n{path.name}  ({info.duration:.1f} s audio, took {took:.2f} s, "
              f"no_speech={no_speech:.2f})\n  -> {text!r}")

    print(f"\nGPU memory used by this run: ~{gpu_memory_used_mb() - before} MB")


if __name__ == "__main__":
    main()
