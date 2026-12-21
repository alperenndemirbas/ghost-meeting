import numpy as np

from ghost_meeting.evaluation.face_metrics import Entry, evaluate

ALI = np.array([1.0, 0.0, 0.0])
VELI = np.array([0.0, 1.0, 0.0])
KNOWN = {"ali": ALI, "veli": VELI}
LIKE_ALI = np.array([0.8, 0.6, 0.0])  # 0.8 like ali, 0.6 like veli


def test_right_name_is_correct():
    result = evaluate([Entry("ali", LIKE_ALI)], KNOWN, threshold=0.7)

    assert (result.correct, result.wrong, result.unknown) == (1, 0, 0)


def test_someone_elses_name_is_wrong():
    result = evaluate([Entry("veli", LIKE_ALI)], KNOWN, threshold=0.7)

    assert (result.correct, result.wrong, result.unknown) == (0, 1, 0)


def test_below_the_threshold_is_unknown_not_wrong():
    result = evaluate([Entry("ali", LIKE_ALI)], KNOWN, threshold=0.9)

    assert (result.correct, result.wrong, result.unknown) == (0, 0, 1)


def test_an_entry_without_a_usable_face_is_unknown():
    result = evaluate([Entry("ali", None)], KNOWN, threshold=0.5)

    assert (result.correct, result.wrong, result.unknown) == (0, 0, 1)


def test_each_person_is_also_tried_as_a_stranger():
    # Without ali in the directory, this face is 0.6 like veli.
    entries = [Entry("ali", LIKE_ALI)]

    assert evaluate(entries, KNOWN, threshold=0.5).strangers_named == 1
    assert evaluate(entries, KNOWN, threshold=0.7).strangers_named == 0


def test_recall_is_the_share_of_right_names():
    entries = [Entry("ali", ALI), Entry("ali", None), Entry("veli", VELI), Entry("veli", VELI)]

    assert evaluate(entries, KNOWN, threshold=0.5).recall == 0.75
