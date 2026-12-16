"""Export the corrected Label Studio labels as a YOLO dataset.

Writes, under data/testset/:
    labels/<frame>.txt         one "0 cx cy w h" line per person (empty file = nobody)
    bright.txt, dim.txt        image lists per lighting condition
    all.yaml, bright.yaml, dim.yaml   dataset files for model.val(data=...)
    labelstudio_export.json    raw export, kept as the source of truth

Usage:
    python scripts/export_yolo.py
"""

import json
from pathlib import Path

import requests
import yaml
from dotenv import dotenv_values

from ghost_meeting.evaluation.labelstudio import final_result, to_yolo_lines

URL = "http://localhost:8080"
PROJECT_ID = 1
ROOT = Path("data/testset").resolve()
SPLITS = ("bright", "dim")


def main() -> None:
    token = dotenv_values("secrets/labelstudio.env")["LS_TOKEN"]
    response = requests.get(
        f"{URL}/api/projects/{PROJECT_ID}/export",
        params={"exportType": "JSON"},
        headers={"Authorization": f"Token {token}"},
    )
    response.raise_for_status()
    tasks = response.json()
    (ROOT / "labelstudio_export.json").write_text(json.dumps(tasks, indent=1))

    # Fail before writing anything if a frame has no ground truth.
    labels = {Path(t["data"]["image"]).name: to_yolo_lines(final_result(t)) for t in tasks}

    label_dir = ROOT / "labels"
    label_dir.mkdir(exist_ok=True)
    for old in label_dir.glob("*.txt"):
        old.unlink()
    for name, lines in labels.items():
        (label_dir / name).with_suffix(".txt").write_text("".join(f"{line}\n" for line in lines))

    for split in SPLITS:
        images = sorted(f"./images/{name}" for name in labels if name.startswith(f"{split}_"))
        (ROOT / f"{split}.txt").write_text("\n".join(images) + "\n")
    for name, val in [("all", "images"), *[(s, f"{s}.txt") for s in SPLITS]]:
        # Ultralytics wants a train entry; we only ever run validation.
        config = {"path": str(ROOT), "train": val, "val": val, "names": {0: "person"}}
        (ROOT / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    boxes = sum(len(lines) for lines in labels.values())
    empty = sum(1 for lines in labels.values() if not lines)
    print(f"{len(labels)} frames, {boxes} boxes, {empty} empty frames -> {label_dir}")
    for split in SPLITS:
        split_labels = [lines for name, lines in labels.items() if name.startswith(f"{split}_")]
        print(f"  {split}: {len(split_labels)} frames, {sum(map(len, split_labels))} boxes")


if __name__ == "__main__":
    main()
