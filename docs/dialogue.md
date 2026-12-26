# The spoken dialogue

```
Piper says the question → beep → silero-vad cuts out the answer → Whisper turbo writes it down
→ gemma (Ollama) fills a JSON form → code checks it → Google Calendar → Piper confirms
→ beep → "hayır, iptal et" cancels the booking
```

Design choices, each one made after measuring on recorded answers:

- **Structured output, not tool calling.** The LLM's job is a one-step classification (reserve / decline / ask again + minutes). Ollama's `format` takes a JSON schema, so the model cannot answer in any other shape. With tool calling the model sometimes wrote the call as plain text.
- **The LLM only fills the form; code makes the booking.** Unknown answers, impossible durations and failures all become "ask again". Bookings are capped at 4 hours and shortened before the next meeting.
- **Filtering Whisper's made-up text.** Whisper writes *something* even for a cough. Segments are dropped when Whisper is unsure of its words, or when they are one of its known YouTube-subtitle lines ("Altyazı M.K."), which it writes from pure noise with high confidence.
- **The wording is part of the design.** People repeat the question's verb, and *"ayır"* was heard as *"hayır"*, so the question says *"rezerve"*. A beep marks when to speak, and every booking can be taken back with *"hayır, iptal et"*, because no prompt rule catches every side conversation with a "yes" in it.
- **Whisper and the LLM are warmed up with real calls at start-up**, so the first answer is not the slow one: Whisper prepares its GPU code on the first call, and Ollama caches the system prompt after the first real question.
- **Every conversation is recorded locally** (`data/dialogues/<time>/trace.json` + WAV): what was heard, Whisper's scores, the LLM's raw answer, the calendar result.

`scripts/try_agent.py` scores an Ollama model on a fixed answer key (48 sentences, including real speech-to-text mistakes and side talk).
