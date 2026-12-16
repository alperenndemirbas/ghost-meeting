import pytest

from ghost_meeting.evaluation.labelstudio import final_result, to_yolo_lines


def rect(x, y, w, h, label="person"):
    return {
        "type": "rectanglelabels",
        "value": {"x": x, "y": y, "width": w, "height": h, "rectanglelabels": [label]},
    }


def test_percent_corner_box_becomes_normalized_center_box():
    # Top-left (20%, 10%), size 40% x 60% -> center (0.4, 0.4), size (0.4, 0.6)
    assert to_yolo_lines([rect(20, 10, 40, 60)]) == ["0 0.400000 0.400000 0.400000 0.600000"]


def test_empty_frame_has_no_lines():
    assert to_yolo_lines([]) == []


def test_box_sticking_out_of_the_image_is_clipped():
    # Drawn from -10% to 30% wide: only 0..30% is inside the image.
    assert to_yolo_lines([rect(-10, 0, 40, 100)]) == ["0 0.150000 0.500000 0.300000 1.000000"]


def test_only_person_rectangles_are_exported():
    other = {"type": "choices", "value": {"choices": ["x"]}}
    assert to_yolo_lines([other, rect(0, 0, 10, 10, label="chair")]) == []


def test_final_result_takes_the_latest_submitted_annotation():
    task = {
        "annotations": [
            {"id": 1, "was_cancelled": False, "result": ["old"]},
            {"id": 2, "was_cancelled": False, "result": ["new"]},
        ]
    }
    assert final_result(task) == ["new"]


def test_skipped_or_unlabeled_frame_is_an_error():
    skipped = {"data": {"image": "a.jpg"}, "annotations": [{"id": 1, "was_cancelled": True, "result": []}]}
    unlabeled = {"data": {"image": "b.jpg"}, "annotations": []}

    for task in (skipped, unlabeled):
        with pytest.raises(ValueError):
            final_result(task)
