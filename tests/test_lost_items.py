from pathlib import Path

from ghost_meeting.evaluation.lost_items import (
    Shot,
    latest_reference,
    missing_shots,
    parse_shots,
    shot_path,
)

LIST = """
| ID | Large item | Where |
|---|---|---|
| L01 | backpack | on a chair |

| ID | No item, but the scene may differ |
|---|---|
| N01 | nothing changed |

| Measure | Target |
|---|---|
| Large items found | at least 90% |
"""


def test_reads_only_shot_rows():
    assert parse_shots(LIST) == [
        Shot("L01", "backpack, on a chair"),
        Shot("N01", "nothing changed"),
    ]


def test_project_shot_list_has_30_unique_shots():
    text = (Path(__file__).parents[1] / "docs/lost_items_test.md").read_text()
    ids = [shot.id for shot in parse_shots(text)]
    assert len(ids) == len(set(ids)) == 30
    assert [sum(i.startswith(g) for i in ids) for g in "LSN"] == [12, 6, 12]


def test_no_reference_in_an_empty_folder(tmp_path):
    assert latest_reference(tmp_path) == 0


def test_latest_reference_is_compared_as_a_number(tmp_path):
    for name in ("R2.png", "R10.png", "R11_L01.png"):
        (tmp_path / name).touch()
    assert latest_reference(tmp_path) == 10


def test_shot_name_carries_its_reference(tmp_path):
    assert shot_path(tmp_path, 2, "L01") == tmp_path / "R2_L01.png"


def test_shot_taken_with_an_older_reference_is_not_missing(tmp_path):
    (tmp_path / "R1_L01.png").touch()
    assert missing_shots(parse_shots(LIST), tmp_path) == [Shot("N01", "nothing changed")]
