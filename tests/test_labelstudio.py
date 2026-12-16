from ghost_meeting.evaluation.labelstudio import Box, to_task


def test_box_in_pixels_becomes_percent_of_image():
    task = to_task("/img/a.jpg", width=2000, height=1000, boxes=[Box(500, 250, 1500, 750, 0.9)])

    result = task["predictions"][0]["result"][0]
    assert result["value"] == {
        "x": 25.0,
        "y": 25.0,
        "width": 50.0,
        "height": 50.0,
        "rotation": 0,
        "rectanglelabels": ["person"],
    }
    assert result["original_width"] == 2000
    assert result["original_height"] == 1000
    assert result["from_name"] == "label"
    assert result["to_name"] == "image"
    assert result["type"] == "rectanglelabels"
    assert result["score"] == 0.9


def test_task_points_at_image_and_names_the_model():
    task = to_task("/img/a.jpg", width=100, height=100, boxes=[], model_version="rtdetr-x")

    assert task["data"] == {"image": "/img/a.jpg"}
    assert task["predictions"][0]["model_version"] == "rtdetr-x"


def test_frame_without_people_has_empty_prediction():
    task = to_task("/img/a.jpg", width=100, height=100, boxes=[])

    assert task["predictions"][0]["result"] == []


def test_each_box_gets_its_own_id():
    boxes = [Box(0, 0, 10, 10, 0.5), Box(20, 20, 30, 30, 0.6)]

    results = to_task("/img/a.jpg", 100, 100, boxes)["predictions"][0]["result"]

    assert len({r["id"] for r in results}) == 2
