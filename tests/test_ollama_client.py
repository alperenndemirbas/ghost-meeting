from ghost_meeting.agent.llm import GPU_LAYERS, LlmClient, LlmReply, OllamaClient

SCHEMA = {"type": "object", "properties": {"decision": {"type": "string"}}}


class FakePost:
    """Stands in for the HTTP call: records the request, returns a canned answer."""

    def __init__(self, answer: dict):
        self.answer = answer
        self.requests: list[tuple[str, dict]] = []
        self.timeouts: list[float] = []

    def __call__(self, url: str, body: dict, timeout: float) -> dict:
        self.requests.append((url, body))
        self.timeouts.append(timeout)
        return self.answer


def text_answer(content: str) -> dict:
    return {"message": {"role": "assistant", "content": content}}


def chat_with(content: str) -> LlmReply:
    return OllamaClient("gemma4", post=FakePost(text_answer(content))).chat([], SCHEMA)


def test_json_answer_is_parsed():
    reply = chat_with('{"decision": "reserve", "duration_minutes": 30}')
    assert reply.data == {"decision": "reserve", "duration_minutes": 30}
    assert reply.text == '{"decision": "reserve", "duration_minutes": 30}'


def test_answer_that_is_not_json_gives_no_data():
    assert chat_with("Ne kadar süre?").data is None


def test_json_that_is_not_an_object_gives_no_data():
    assert chat_with('["reserve", 30]').data is None


def test_request_sends_the_schema_and_asks_for_a_deterministic_answer():
    post = FakePost(text_answer("{}"))
    messages = [{"role": "user", "content": "Evet"}]
    OllamaClient("gemma4", host="http://localhost:11434", post=post).chat(messages, SCHEMA)

    url, body = post.requests[0]
    assert url == "http://localhost:11434/api/chat"
    assert body["model"] == "gemma4"
    assert body["messages"] == messages
    assert body["format"] == SCHEMA  # the model can only write text that fits it
    assert "tools" not in body
    assert body["stream"] is False
    assert body["think"] is False  # thinking makes it slower and adds nothing here
    assert body["options"]["temperature"] == 0  # same answer every time


def test_warm_up_loads_the_model_without_asking_anything():
    post = FakePost({})
    OllamaClient("gemma4", post=post).warm_up()
    url, body = post.requests[0]
    assert url.endswith("/api/chat")
    assert body["model"] == "gemma4" and body["messages"] == []


def test_every_request_uses_the_same_number_of_gpu_layers():
    # A different number would make Ollama load the whole model again.
    post = FakePost(text_answer("{}"))
    client = OllamaClient("gemma4", post=post)
    client.warm_up()
    client.chat([], SCHEMA)
    layers = [body["options"]["num_gpu"] for _, body in post.requests]
    assert layers == [GPU_LAYERS, GPU_LAYERS]


def test_ollama_client_fits_the_port():
    client: LlmClient = OllamaClient("gemma4", post=FakePost(text_answer("{}")))
    assert client is not None


# --- Where the time goes (live answers sometimes took ~6 s instead of ~2.5 s) ---


def test_ollamas_own_timings_are_kept_in_seconds():
    answer = text_answer("{}") | {
        "total_duration": 2_600_000_000,  # Ollama reports nanoseconds
        "load_duration": 50_000_000,
        "prompt_eval_count": 900,
        "prompt_eval_duration": 1_800_000_000,
        "eval_count": 20,
        "eval_duration": 700_000_000,
    }
    reply = OllamaClient("gemma4", post=FakePost(answer)).chat([], SCHEMA)
    assert reply.timings == {
        "total": 2.6,
        "load": 0.05,  # large = the model had to be loaded again
        "prompt": 1.8,
        "prompt_tokens": 900,
        "generate": 0.7,
        "generated_tokens": 20,
    }


def test_answer_without_timings_gives_none():
    assert chat_with("{}").timings is None


def test_warm_up_waits_long_enough_for_a_cold_load():
    # Giving up cancels the load in Ollama: the first load after a reboot took over 2 min.
    post = FakePost({})
    OllamaClient("gemma4", post=post).warm_up()
    assert post.timeouts[0] >= 600


def test_a_question_does_not_wait_that_long():
    post = FakePost(text_answer("{}"))
    OllamaClient("gemma4", post=post).chat([], SCHEMA)
    assert post.timeouts[0] <= 120
