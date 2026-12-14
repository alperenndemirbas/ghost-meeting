"""Measure how well an Ollama model understands answers to the reservation question:
python scripts/try_agent.py [--model gemma4-abl-text]

Each answer has an expected decision (our own answer key). Prints every
answer with the decision and the time it took, then the score. Rerun it with
another --model to compare models on the same key.
"""

import argparse
import time

from ghost_meeting.agent.llm import OllamaClient
from ghost_meeting.agent.reservation import AskAgain, Decline, Reserve, ReservationAgent

CASES = [
    # plain yes, no duration -> default hour
    ("Evet.", Reserve(60)),
    ("Tabii ayıralım.", Reserve(60)),
    ("Olur, ayırın lütfen.", Reserve(60)),
    ("Evet, odayı ayrılın.", Reserve(60)),  # real STT mistake for "ayıralım"
    ("Elbet.", Reserve(60)),  # real STT output for a short "Evet."
    # durations
    ("Evet, bir saatliğine lazım.", Reserve(60)),
    ("Yarım saat yeter herhalde.", Reserve(30)),
    ("Olur, kırk beş dakika.", Reserve(45)),
    ("Evet, 2 saatliğine ayıralım.", Reserve(120)),
    ("Bir buçuk saat lazım.", Reserve(90)),
    ("20 dakikalık bir görüşmem var, ayırın.", Reserve(20)),
    # no
    ("Hayır, teşekkürler.", Decline()),
    ("Yok, gerek yok.", Decline()),
    ("Hayır, birazdan çıkacağım.", Decline()),
    ("İstemiyorum.", Decline()),
    # unclear
    ("Prenel de mal, reser ve asyonantı.", AskAgain()),  # real garbled STT output
    ("Bugün hava çok güzel.", AskAgain()),
    ("Hmm, bilmiyorum.", AskAgain()),
    ("Kevlet.", AskAgain()),  # real STT output for a short "Evet.": not a word
    ("İçim sıkıydı.", AskAgain()),  # what Whisper made of a cough
    # several people talking: Whisper writes them all as one text
    ("Evet ayıralım. Evet, bir saat yeter.", Reserve(60)),
    ("Ayıralım mı? Evet, yarım saat ayıralım.", Reserve(30)),
    ("Hayır. Yok gerek yok, birazdan çıkıyoruz.", Decline()),
    ("Evet ayıralım. Yok bence gerek yok.", AskAgain()),
    ("Hayır istemiyoruz. Bence ayıralım ama, iki saat.", AskAgain()),
    # answers to the "rezerve edeyim mi?" question (some are real Whisper small output)
    ("Evet, rezerve et.", Reserve(60)),
    ("Evet, rezervet.", Reserve(60)),  # small for "Evet, rezerve et."
    ("Evet, yarım saatliğini rezerve et.", Reserve(30)),
    ("45 dakika rezerv ve eti lütfen.", Reserve(45)),  # small for "Kırk beş dakika rezerve et lütfen."
    ("Hayır, rezerve etme.", Decline()),
    ("Hayır lezzar ve etme.", Decline()),  # small for "Hayır, rezerve etme."
    # real live-test output (2026-12-14)
    ("Bir saati kayır.", Reserve(60)),  # small for "Bir saatlik ayır."
    ("Allah Allah", AskAgain()),
    # side talk picked up while the room listens: a "yes" not meant for us must not book.
    # Only the first three are examples in the prompt; the rest were never shown to it.
    ("Evet evet, toplantı notlarını okudum.", AskAgain()),
    ("Evet, haklısın, sunum hazır.", AskAgain()),
    ("Tamam yarım saat sonra çıkıyoruz.", AskAgain()),
    ("Olur, akşam ararım seni.", AskAgain()),
    ("Evet anne, birazdan geliyorum.", AskAgain()),
    ("Tabii, raporu yarın atarım.", AskAgain()),
    ("Evet, projeyi bitirdik sayılır.", AskAgain()),
    ("Evet, müşteri iki saat sonra arayacak.", AskAgain()),
    ("Evet, bir saat sürdü toplantı.", AskAgain()),  # still books: caught by the undo step
    ("Olur, kahve alalım o zaman.", AskAgain()),  # still books: caught by the undo step
    # real yeses that mention other things: must still book
    ("Birazcık var evet. Telefonun için demiyorum, bunun için konuşuyorum. Rezerve edebiliriz.", Reserve(60)),
    ("Evet, toplantımız var, bir saat ayırın.", Reserve(60)),
    ("Evet, sunum yapacağız, iki saat lazım.", Reserve(120)),
    ("Olabilir.", Reserve(60)),
    ("Edebilirsin.", Reserve(60)),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma4-abl-text")
    args = parser.parse_args()

    client = OllamaClient(args.model)
    started = time.perf_counter()
    client.warm_up()
    print(f"Loaded {args.model} in {time.perf_counter() - started:.1f} s\n")

    agent = ReservationAgent(client)
    correct, total_time = 0, 0.0
    for answer, expected in CASES:
        started = time.perf_counter()
        decision = agent.decide(answer)
        took = time.perf_counter() - started
        total_time += took
        ok = decision == expected
        correct += ok
        mark = "ok " if ok else "XX "
        print(f"{mark}{took:4.1f}s  {answer!r:45} -> {decision}"
              + ("" if ok else f"   (expected {expected})"))

    print(f"\n{correct}/{len(CASES)} correct, average {total_time / len(CASES):.1f} s")


if __name__ == "__main__":
    main()
