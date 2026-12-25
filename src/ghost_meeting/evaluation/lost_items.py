"""The lost item test set: which shots it needs and how the files are named.

R1.png       reference 1: the empty zone
R1_L01.png   shot L01, to be compared with reference 1

A new reference is needed whenever the phone moves, so each shot carries the
number of the reference it belongs to.
"""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Shot:
    id: str
    description: str


def parse_shots(markdown: str) -> list[Shot]:
    """Read the shot tables of docs/lost_items_test.md, in order."""
    shots = []
    for line in markdown.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if re.fullmatch(r"[LSN]\d\d", cells[0]):
            shots.append(Shot(cells[0], ", ".join(cells[1:])))
    return shots


def reference_path(folder: Path, number: int) -> Path:
    return folder / f"R{number}.png"


def shot_path(folder: Path, reference: int, shot_id: str) -> Path:
    return folder / f"R{reference}_{shot_id}.png"


def latest_reference(folder: Path) -> int:
    """Number of the newest reference, 0 if there is none yet."""
    matches = (re.fullmatch(r"R(\d+)\.png", path.name) for path in folder.glob("R*.png"))
    return max((int(match[1]) for match in matches if match), default=0)


def missing_shots(shots: list[Shot], folder: Path) -> list[Shot]:
    return [shot for shot in shots if not any(folder.glob(f"R*_{shot.id}.png"))]
