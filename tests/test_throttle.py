from ghost_meeting.vision.throttle import Throttle


def test_first_call_is_always_due():
    assert Throttle(per_second=5).due(100.0)


def test_not_due_again_before_the_interval():
    throttle = Throttle(per_second=5)  # every 0.2 s
    throttle.due(100.0)

    assert not throttle.due(100.1)
    assert throttle.due(100.2)


def test_30_fps_stream_gives_5_detections_per_second():
    throttle = Throttle(per_second=5)
    frame_times = [i / 30 for i in range(30)]  # one second of a 30 fps stream

    assert sum(throttle.due(t) for t in frame_times) == 5


def test_slow_stream_is_not_throttled_further():
    throttle = Throttle(per_second=5)
    frame_times = [i / 3 for i in range(3)]  # 3 fps stream, slower than the limit

    assert all(throttle.due(t) for t in frame_times)


def test_no_limit_means_every_frame():
    throttle = Throttle(per_second=None)

    assert all(throttle.due(t) for t in (0.0, 0.0, 0.001))
