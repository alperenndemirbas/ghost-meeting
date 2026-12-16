"""Build the person detector's TensorRT FP16 engine for this machine.

An engine is compiled for one GPU model and one TensorRT version, so it is
built where it runs, never copied. Takes ~2 minutes.

Why not `model.export(format="engine", half=True)`: TensorRT 11 removed the
FP16 builder flag, and Ultralytics then needs NVIDIA ModelOpt (~500 MB, and it
changes shared packages). Converting the ONNX graph to FP16 ourselves and
letting TensorRT build that graph gives the same engine.

Usage:
    python scripts/export_trt.py
"""

import argparse
import ast
from pathlib import Path

import onnx
from onnxconverter_common import float16
from ultralytics import YOLO
from ultralytics.utils.export.engine import onnx2engine

from ghost_meeting.vision.detector import DEFAULT_MODEL, FALLBACK_MODEL


def ultralytics_metadata(model: onnx.ModelProto) -> dict:
    """The metadata Ultralytics stores in the ONNX file, as values instead of strings.

    Ultralytics reads it back from the engine to know the class names, input size, etc.
    """
    metadata = {}
    for prop in model.metadata_props:
        try:
            metadata[prop.key] = ast.literal_eval(prop.value)  # '32' -> 32, "{0: 'person'}" -> dict
        except (ValueError, SyntaxError):
            metadata[prop.key] = prop.value  # plain text: description, date, ...
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default=FALLBACK_MODEL)
    parser.add_argument("--out", default=DEFAULT_MODEL)
    # A 16:9 frame scaled to 640 wide is 360 high, padded to a multiple of 32: 384.
    # PyTorch uses this size by itself; a square 640x640 engine would waste work on padding.
    parser.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], metavar=("H", "W"))
    args = parser.parse_args()

    onnx_path = Path(YOLO(args.weights).export(format="onnx", imgsz=args.imgsz))
    model = onnx.load(onnx_path)
    metadata = {**ultralytics_metadata(model), "half": True}

    # Weights and math in FP16; input and output stay FP32 so callers see no change.
    fp16_path = onnx_path.with_name(onnx_path.stem + "_fp16.onnx")
    onnx.save(float16.convert_float_to_float16(model, keep_io_types=True), fp16_path)

    onnx2engine(str(fp16_path), args.out, shape=(1, 3, *args.imgsz), metadata=metadata)
    print(f"Built {args.out}")


if __name__ == "__main__":
    main()
