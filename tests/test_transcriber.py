from dataclasses import dataclass

import numpy as np

from ghost_meeting.audio.stt import Transcriber


@dataclass
class FakeSegment:
    text: str
    avg_logprob: float = -0.3  # confident, like clear speech
    no_speech_prob: float = 0.0  # what large-v3-turbo always reports


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel: returns prepared segments
    and remembers how it was called."""

    def __init__(self, segments: list[FakeSegment]):
        self.segments = segments
        self.calls: list[dict] = []

    def transcribe(self, audio, **options):
        self.calls.append({"audio": audio, **options})
        return iter(self.segments), None  # real one returns (generator, info)


AUDIO = np.zeros(16_000, dtype=np.float32)


def test_returns_the_text_of_all_segments_joined():
    model = FakeWhisper([FakeSegment(" Evet,"), FakeSegment(" rezerve et. ")])
    assert Transcriber(model)(AUDIO) == "Evet, rezerve et."


def test_asks_for_turkish_and_passes_the_audio_through():
    model = FakeWhisper([FakeSegment("Evet.")])
    Transcriber(model)(AUDIO)

    assert model.calls[0]["language"] == "tr"
    assert model.calls[0]["audio"] is AUDIO


def test_unsure_text_is_dropped():
    # Real numbers: turbo made "Bu da." out of mumbling.
    model = FakeWhisper([FakeSegment("Bu da.", avg_logprob=-1.20)])
    assert Transcriber(model)(AUDIO) is None


def test_quiet_real_answer_is_kept():
    # Real numbers: a quiet live "Olabilir.", the least sure real speech we measured.
    model = FakeWhisper([FakeSegment("Olabilir.", avg_logprob=-0.92)])
    assert Transcriber(model)(AUDIO) == "Olabilir."


def test_known_made_up_lines_are_dropped_however_sure():
    # Real numbers: turbo writes these from pure noise or a quiet word, confidently.
    for line, logprob in [
        ("Altyazı M.K.", -0.10),
        ("İzlediğiniz için teşekkür ederim.", -0.48),
        ("Abone olmayı unutmayın.", -0.30),
        ("Bir sonraki videoda görüşürüz.", -0.40),
    ]:
        model = FakeWhisper([FakeSegment(line, avg_logprob=logprob)])
        assert Transcriber(model)(AUDIO) is None, line


def test_known_lines_are_matched_whatever_the_case():
    # Python's "İ".lower() is "i" + a combining dot, which would not match "izlediğiniz".
    model = FakeWhisper([FakeSegment("İZLEDİĞİNİZ İÇİN TEŞEKKÜR EDERİM")])
    assert Transcriber(model)(AUDIO) is None


def test_ordinary_thanks_is_not_a_known_made_up_line():
    model = FakeWhisper([FakeSegment("Hayır, teşekkürler.")])
    assert Transcriber(model)(AUDIO) == "Hayır, teşekkürler."


def test_only_the_doubtful_segment_is_dropped():
    model = FakeWhisper([FakeSegment("Altyazı M.K."), FakeSegment("Evet.")])
    assert Transcriber(model)(AUDIO) == "Evet."


def test_empty_text_gives_none():
    model = FakeWhisper([FakeSegment("   ")])
    assert Transcriber(model)(AUDIO) is None


def test_no_segments_gives_none():
    assert Transcriber(FakeWhisper([]))(AUDIO) is None


def test_threshold_can_be_tuned():
    model = FakeWhisper([FakeSegment("Tamam.", avg_logprob=-1.1)])
    assert Transcriber(model, min_avg_logprob=-1.2)(AUDIO) == "Tamam."


def test_transcribe_keeps_the_scores_of_every_segment_for_the_trace():
    model = FakeWhisper(
        [FakeSegment("Bu da.", avg_logprob=-1.20), FakeSegment("Evet.", avg_logprob=-0.3)]
    )
    transcript = Transcriber(model).transcribe(AUDIO)

    assert transcript.text == "Evet."
    first, second = transcript.segments
    assert (first.text, first.no_speech_prob, first.avg_logprob, first.kept) == (
        "Bu da.", 0.0, -1.20, False
    )
    assert second.kept


def test_warm_up_runs_the_model_once_like_a_real_answer():
    # The first call prepares the GPU code (seconds); better at start-up than mid-dialogue.
    model = FakeWhisper([FakeSegment("Altyazı M.K.")])
    Transcriber(model).warm_up()

    assert len(model.calls) == 1
    assert model.calls[0]["language"] == "tr"
    assert len(model.calls[0]["audio"]) == 16_000  # one second of silence
