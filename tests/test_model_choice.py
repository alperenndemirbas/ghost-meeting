from ghost_meeting.vision.detector import choose_model


def test_existing_engine_is_used(tmp_path):
    engine = tmp_path / "yolo26n_fp16.engine"
    engine.touch()

    assert choose_model(str(engine), fallback="models/yolo26n.pt") == str(engine)


def test_missing_engine_falls_back_with_a_warning(tmp_path, capsys):
    engine = tmp_path / "yolo26n_fp16.engine"

    assert choose_model(str(engine), fallback="models/yolo26n.pt") == "models/yolo26n.pt"
    assert "export_trt.py" in capsys.readouterr().out


def test_other_paths_are_left_alone(tmp_path):
    # A .pt name that is not on disk is Ultralytics' business (it may download it).
    assert choose_model("yolov8n.pt", fallback="models/yolo26n.pt") == "yolov8n.pt"
