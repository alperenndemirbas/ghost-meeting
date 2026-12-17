"""Understands the answer to "Shall we book the room for you?".

The LLM is the secretary: it reads the free-form Turkish answer and fills in a
form (a JSON object that must fit SCHEMA, e.g. {"decision": "reserve",
"duration_minutes": 30}). This code is the manager: it checks the form and turns
it into one of three decisions. The LLM never touches the calendar itself.

Why not tool calling: this is a one-step classification, the model never acts
and looks at a result. With tools gemma4 sometimes wrote the call as plain text;
a schema makes any other shape impossible.
"""

from dataclasses import dataclass

from ghost_meeting.agent.llm import LlmClient, LlmReply

# "rezerve" on purpose, not "ayır": people echo the question's verb, and in live
# tests Whisper heard "saatlik ayır" as "saatlik hayır" (a yes turned into a no).
QUESTION = "Odayı sizin adınıza rezerve edeyim mi?"

DEFAULT_MINUTES = 60
MAX_MINUTES = 240  # nobody books a room on the spot for a whole day

SYSTEM_PROMPT = (
    "Bir toplantı odasının asistanısın. Odadaki kişiye sesli olarak "
    f"'{QUESTION}' diye soruldu ve cevabı konuşma tanıma ile yazıya çevrildi; "
    "yazım hataları olabilir. Cevabı JSON olarak ver: decision ve duration_minutes "
    "alanlarını doldur.\n"
    "Kurallar:\n"
    "- Kabul (evet, olur, tabii, elbette, rezerve et, ayırın) ise decision = reserve. Süre söylediyse "
    f"dakikaya çevir (yarım saat = 30, bir buçuk saat = 90). Süre yoksa {DEFAULT_MINUTES} kullan.\n"
    "- Ret (hayır, yok, gerek yok, istemiyorum, rezerve etme, teşekkürler hayır) ise decision = decline.\n"
    "- Cevap anlamsızsa, Türkçe olmayan ya da tanınmayan bir kelimeyse veya soruyla "
    "ilgisizse decision = ask_again.\n"
    "- Odada birden fazla kişi konuşmuş olabilir; metin birkaç kişinin sözlerini içerebilir. "
    "Hepsi aynı yöndeyse ona göre karar ver; biri kabul edip biri reddediyorsa ask_again.\n"
    "- Cevap soruya verilmiş olmalı. Kişi başka bir konuda konuşuyorsa (biriyle sohbet, "
    "telefon, başka bir işten bahsetme) içinde 'evet', 'olur' ya da bir süre geçse bile "
    "ask_again. Örnek: 'Evet, sunum hazır.', 'Evet, notları okudum.', "
    "'Yarım saat sonra çıkıyoruz.' -> ask_again.\n"
    "- decision reserve değilse duration_minutes = 0."
)

# Ollama turns this into a grammar: the model cannot write anything else.
# No "reason" field: measured with try_agent.py, writing a why first made gemma4
# slower (3.7 s vs 2.1 s) and talk itself into wrong answers (23/25 vs 24/25).
SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["reserve", "decline", "ask_again"]},
        "duration_minutes": {"type": "integer"},
    },
    "required": ["decision", "duration_minutes"],
}


@dataclass(frozen=True)
class Reserve:
    minutes: int


@dataclass(frozen=True)
class Decline:
    pass


@dataclass(frozen=True)
class AskAgain:
    pass


Decision = Reserve | Decline | AskAgain


class ReservationAgent:
    def __init__(self, llm: LlmClient) -> None:
        self._llm = llm

    def warm_up(self) -> None:
        """Asks one real question and throws the answer away.

        Ollama keeps the prompt it has read, so the first real answer does not
        read the whole system prompt again (measured: ~3.5 s -> ~0.3 s).
        Load the model first (OllamaClient.warm_up): this call has the normal timeout.
        """
        self.decide_with_reply("Evet.")

    def decide(self, answer: str) -> Decision:
        """Errors from the LLM (e.g. Ollama not running) are left to the caller."""
        return self.decide_with_reply(answer)[0]

    def decide_with_reply(self, answer: str) -> tuple[Decision, LlmReply]:
        """Like decide, but also returns the LLM's raw reply (for the trace)."""
        reply = self._llm.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "assistant", "content": QUESTION},
                {"role": "user", "content": answer},
            ],
            SCHEMA,
        )
        return _check(reply), reply


def _check(reply: LlmReply) -> Decision:
    """The manager's check: anything unexpected becomes "ask again"."""
    data = reply.data or {}
    decision = data.get("decision")
    if decision == "decline":
        return Decline()
    if decision == "reserve":
        minutes = _minutes(data.get("duration_minutes", DEFAULT_MINUTES))
        return AskAgain() if minutes is None else Reserve(min(minutes, MAX_MINUTES))
    return AskAgain()  # "ask_again", unreadable JSON or a value we never offered


def _minutes(value: object) -> int | None:
    try:
        minutes = int(value)  # the model sometimes sends "30" instead of 30
    except (TypeError, ValueError):
        return None
    return minutes if minutes > 0 else None
