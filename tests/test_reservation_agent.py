import pytest

from ghost_meeting.agent.llm import LlmReply
from ghost_meeting.agent.reservation import (
    MAX_MINUTES,
    AskAgain,
    Decline,
    Reserve,
    ReservationAgent,
)


class FakeLlm:
    """Stands in for the Ollama client: answers with a prepared reply and
    remembers what it was sent."""

    def __init__(self, reply: LlmReply):
        self.reply = reply
        self.calls: list[dict] = []

    def chat(self, messages, schema):
        self.calls.append({"messages": messages, "schema": schema})
        return self.reply


def decide(reply: LlmReply, text: str = "Evet, bir saatliğine."):
    return ReservationAgent(FakeLlm(reply)).decide(text)


def answer(decision: str, **fields) -> LlmReply:
    data = {"decision": decision, **fields}
    return LlmReply(text=str(data), data=data)


def test_reserve_with_the_spoken_duration():
    assert decide(answer("reserve", duration_minutes=45)) == Reserve(45)


def test_decline():
    assert decide(answer("decline")) == Decline()


def test_ask_again():
    assert decide(answer("ask_again")) == AskAgain()


def test_answer_that_could_not_be_read_means_ask_again():
    assert decide(LlmReply(text="Ne kadar süre?", data=None)) == AskAgain()


def test_unknown_decision_means_ask_again():
    assert decide(answer("delete_all_meetings")) == AskAgain()


def test_duration_is_ignored_unless_reserving():
    assert decide(answer("decline", duration_minutes=60)) == Decline()


def test_missing_duration_defaults_to_one_hour():
    assert decide(answer("reserve")) == Reserve(60)


def test_duration_given_as_text_is_accepted():
    assert decide(answer("reserve", duration_minutes="30")) == Reserve(30)


@pytest.mark.parametrize("bad", [0, -15, "bir saat", None])
def test_nonsense_duration_means_ask_again(bad):
    assert decide(answer("reserve", duration_minutes=bad)) == AskAgain()


def test_too_long_is_capped():
    assert decide(answer("reserve", duration_minutes=600)) == Reserve(MAX_MINUTES)


def test_the_llm_sees_the_question_the_answer_and_the_schema():
    llm = FakeLlm(answer("decline"))
    ReservationAgent(llm).decide("Yok, gerek yok.")

    messages = llm.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[-2] == {"role": "assistant", "content": "Odayı sizin adınıza rezerve edeyim mi?"}
    assert messages[-1] == {"role": "user", "content": "Yok, gerek yok."}
    schema = llm.calls[0]["schema"]
    assert schema["properties"]["decision"]["enum"] == ["reserve", "decline", "ask_again"]


def test_decide_with_reply_also_returns_what_the_llm_said():
    reply = answer("decline")
    decision, raw = ReservationAgent(FakeLlm(reply)).decide_with_reply("Hayır")
    assert decision == Decline()
    assert raw is reply


def test_warm_up_asks_a_real_question_so_the_next_one_starts_warm():
    # Ollama keeps the prompt it has read; an identical start is not read again.
    warm, real = FakeLlm(answer("reserve")), FakeLlm(answer("reserve"))
    ReservationAgent(warm).warm_up()
    ReservationAgent(real).decide("Hayır.")

    assert len(warm.calls) == 1
    assert warm.calls[0]["messages"][:-1] == real.calls[0]["messages"][:-1]
    assert warm.calls[0]["schema"] == real.calls[0]["schema"]


def test_warm_up_ignores_what_the_llm_answered():
    ReservationAgent(FakeLlm(LlmReply(text="?", data=None))).warm_up()
