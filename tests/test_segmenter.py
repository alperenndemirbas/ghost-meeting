import numpy as np

from ghost_meeting.audio.segmenter import SpeechSegmenter

# Small numbers keep the tests readable: 3 speech chunks start an utterance,
# 4 silent chunks end it, and 2 chunks from before the start are kept.
SPEECH, SILENCE = 0.9, 0.1


def make_segmenter() -> SpeechSegmenter:
    return SpeechSegmenter(
        threshold=0.5, min_speech_chunks=3, min_silence_chunks=4, pre_roll_chunks=2
    )


def feed(segmenter: SpeechSegmenter, probs: list[float]) -> list[np.ndarray]:
    """Feeds one fake chunk per probability; chunk i holds the single value i,
    so a test can see exactly which chunks ended up in a segment."""
    segments = []
    for i, prob in enumerate(probs):
        segment = segmenter.feed(prob, np.array([i], dtype=np.float32))
        if segment is not None:
            segments.append(segment)
    return segments


def test_silence_produces_no_segment():
    assert feed(make_segmenter(), [SILENCE] * 20) == []


def test_speech_followed_by_silence_produces_one_segment():
    probs = [SPEECH] * 5 + [SILENCE] * 4
    segments = feed(make_segmenter(), probs)

    assert len(segments) == 1
    assert segments[0].tolist() == list(range(9))  # speech + trailing silence


def test_segment_is_not_released_before_enough_silence():
    probs = [SPEECH] * 5 + [SILENCE] * 3  # one silent chunk short
    assert feed(make_segmenter(), probs) == []


def test_short_blip_is_ignored():
    probs = [SPEECH] * 2 + [SILENCE] * 10  # a cough: below min_speech_chunks
    assert feed(make_segmenter(), probs) == []


def test_short_pause_does_not_split_the_utterance():
    probs = [SPEECH] * 4 + [SILENCE] * 3 + [SPEECH] * 4 + [SILENCE] * 4
    segments = feed(make_segmenter(), probs)

    assert len(segments) == 1
    assert segments[0].tolist() == list(range(15))


def test_pre_roll_keeps_the_start_of_the_word():
    # Chunks 0-5 are silent, speech starts at chunk 6. With pre_roll_chunks=2
    # the segment must begin at chunk 4, not at 6.
    probs = [SILENCE] * 6 + [SPEECH] * 4 + [SILENCE] * 4
    segments = feed(make_segmenter(), probs)

    assert len(segments) == 1
    assert segments[0].tolist()[0] == 4
    assert segments[0].tolist()[-1] == 13


def test_two_utterances_produce_two_segments():
    one = [SPEECH] * 3 + [SILENCE] * 4
    segments = feed(make_segmenter(), one + one)

    assert len(segments) == 2
    assert segments[0].tolist() == list(range(0, 7))
    # Chunks 5 and 6 were already released with the first segment, so the
    # second one's pre-roll must not repeat them.
    assert segments[1].tolist() == list(range(7, 14))


def test_threshold_itself_counts_as_speech():
    probs = [0.5] * 3 + [SILENCE] * 4
    assert len(feed(make_segmenter(), probs)) == 1


def test_is_speaking_follows_the_state():
    segmenter = make_segmenter()
    assert not segmenter.is_speaking
    feed(segmenter, [SPEECH] * 3)
    assert segmenter.is_speaking
    feed(segmenter, [SILENCE] * 4)  # utterance released
    assert not segmenter.is_speaking
