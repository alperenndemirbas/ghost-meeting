from ghost_meeting.evaluation.metrics import FrameResult, iou, match_frame, summarize


def test_iou_of_identical_boxes_is_one():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_of_disjoint_boxes_is_zero():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_of_half_overlap():
    # Overlap 5x10 = 50, union 100 + 100 - 50 = 150.
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == 50 / 150


def test_each_truth_box_can_be_matched_once():
    truth = [(0, 0, 10, 10)]
    preds = [((0, 0, 10, 10), 0.9), ((1, 0, 11, 10), 0.8)]  # duplicate detection

    result = match_frame(truth, preds)

    assert (result.tp, result.fp, result.fn) == (1, 1, 0)


def test_more_confident_prediction_is_matched_first():
    truth = [(0, 0, 10, 10)]
    preds = [((3, 0, 13, 10), 0.5), ((0, 0, 10, 10), 0.9)]

    result = match_frame(truth, preds)

    assert result.matched_ious == [1.0]


def test_low_overlap_is_a_miss_and_a_false_alarm():
    result = match_frame([(0, 0, 10, 10)], [((8, 0, 18, 10), 0.9)])

    assert (result.tp, result.fp, result.fn) == (0, 1, 1)


def test_empty_frame_with_no_predictions_is_all_zero():
    result = match_frame([], [])

    assert (result.tp, result.fp, result.fn) == (0, 0, 0)


def test_summary_counts_people_and_room_state():
    frames = [
        FrameResult(tp=2, fp=0, fn=0, truth_count=2, pred_count=2),  # exact
        FrameResult(tp=0, fp=0, fn=1, truth_count=1, pred_count=0),  # missed: room looks empty
        FrameResult(tp=0, fp=1, fn=0, truth_count=0, pred_count=1),  # ghost: empty room looks used
        FrameResult(tp=1, fp=0, fn=1, truth_count=2, pred_count=1),  # undercount, still occupied
    ]

    s = summarize(frames)

    assert s["precision"] == 3 / 4
    assert s["recall"] == 3 / 5
    assert s["count_exact"] == 1 / 4
    assert s["undercount_frames"] == 2
    assert s["overcount_frames"] == 1
    assert s["occupied_seen_empty"] == 1
    assert s["empty_seen_occupied"] == 1
    assert s["occupancy_accuracy"] == 2 / 4
