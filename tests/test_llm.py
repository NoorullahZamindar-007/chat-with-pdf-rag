import json
import urllib.error
from io import BytesIO
from types import SimpleNamespace

import pytest


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return BytesIO(json.dumps(self.payload).encode("utf-8"))

    def __exit__(self, exc_type, exc, traceback):
        return False


def test_config_reads_ollama_llm_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "llama3.1:8b")

    from src.config import get_settings

    settings = get_settings()

    assert settings.ollama_llm_model == "llama3.1:8b"
    assert settings.ollama_model == "llama3.1:8b"


def test_get_llm_client_rejects_missing_groq_key():
    from src.llm import MissingApiKeyError, get_llm_client

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(MissingApiKeyError, match="GROQ_API_KEY"):
        get_llm_client(settings)


def test_get_llm_client_rejects_non_string_provider():
    from src.llm import get_llm_client

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="test-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
        llm_timeout=60,
    )

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm_client(settings, provider=123)
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm_client(SimpleNamespace(**{**settings.__dict__, "llm_provider": None}))
    # An explicit blank/falsy provider is not an omitted one: "" used
    # to fall through `provider or settings...` and silently build
    # the configured client, while "   " correctly raised.
    for blank in ("", False, 0):
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            get_llm_client(settings, provider=blank)


def test_generate_answer_uses_groq_payload(monkeypatch):
    from src import llm

    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeHTTPResponse({"choices": [{"message": {"content": "answer"}}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="secret-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    answer = llm.generate_answer("Use only context", settings=settings)

    assert answer == "answer"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    headers = {key.lower(): value for key, value in captured["headers"].items()}
    assert headers["accept"] == "application/json"
    assert headers["authorization"] == "Bearer secret-key"
    assert headers["user-agent"] == "chat-with-pdf-rag/1.0"
    assert captured["payload"]["temperature"] == 0
    assert captured["payload"]["max_tokens"] == 800
    assert captured["payload"]["model"] == "llama-3.1-8b-instant"
    assert "secret-key" not in str(captured["payload"])


def test_null_llm_content_is_an_unexpected_response_error(monkeypatch):
    """A null content field must not escape as a bare AttributeError.

    Both providers call .strip() on the reply content; a model reply
    with content=None (filtered/empty) used to leak AttributeError to
    the user instead of the clean "unexpected response" error.
    """
    from src import llm

    def fake_groq_urlopen(request, timeout):
        return FakeHTTPResponse({"choices": [{"message": {"content": None}}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_groq_urlopen)

    groq_settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="secret-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="unexpected response"):
        llm.generate_answer("hello", settings=groq_settings)

    def fake_ollama_urlopen(request, timeout):
        return FakeHTTPResponse({"message": {"content": None}})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_ollama_urlopen)

    ollama_settings = SimpleNamespace(
        llm_provider="ollama",
        groq_api_key="",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="unexpected response"):
        llm.generate_answer("hello", settings=ollama_settings)


def test_ollama_connection_error_is_helpful(monkeypatch):
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="ollama",
        groq_api_key="",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="Ollama server is not running"):
        llm.generate_answer("hello", settings=settings)


def test_truncated_llm_response_is_an_api_error(monkeypatch):
    """A response cut off mid-read must not escape as a bare traceback.

    IncompleteRead (and a reset connection) is not a URLError, so it
    used to leak out of _post_json as a raw http.client/OSError error
    and surface in the app as an "Unknown error" instead of the real
    cause.
    """
    import http.client

    from src import llm

    def fake_urlopen(request, timeout):
        raise http.client.IncompleteRead(b"partial", 100)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="secret-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="API request failed"):
        llm.generate_answer("hello", settings=settings)


def test_non_utf8_llm_response_is_an_api_error(monkeypatch):
    """A non-UTF-8 response body must not escape as a bare traceback.

    The body is decoded before json.loads is reached, so a
    UnicodeDecodeError used to leak out of _post_json raw and surface
    in the app as an "Unknown error" instead of the real cause.
    """
    from src import llm

    class NonUtf8Response:
        def __enter__(self):
            return BytesIO(b"\xff\xfe not json \x80\x81")

        def __exit__(self, exc_type, exc, traceback):
            return False

    def fake_urlopen(request, timeout):
        return NonUtf8Response()

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="secret-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="not valid UTF-8/JSON"):
        llm.generate_answer("hello", settings=settings)


def test_groq_rate_limit_is_reported_as_a_clear_error(monkeypatch):
    """A Groq 429 must tell the user to wait and retry, not dump a raw body.

    Groq's free tier rate-limits frequently; the generic
    "API request failed: <raw body>" message gave no hint to wait
    before retrying.
    """
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            429,
            "Too Many Requests",
            {},
            BytesIO(b'{"error": {"message": "Rate limit reached"}}'),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="test-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="rate limit"):
        llm.generate_answer("hello", settings=settings)


def test_groq_rate_limit_naming_the_model_is_not_model_not_found(monkeypatch):
    """A Groq 429 names the model in its body; it must still read as a rate limit.

    Groq's real 429 body is "Rate limit reached for model
    llama-3.1-8b-instant in organization org_... on tokens per day
    (TPD): ...". The "model" substring check used to run before the
    429 branch, so this was reported as "Model not found" and told
    the user to check the model instead of waiting and retrying. A
    plain "rate limit" match cannot tell the two apart (the wrong
    message contains the body too), so assert the negative as well.
    """
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            429,
            "Too Many Requests",
            {},
            BytesIO(
                b'{"error": {"message": "Rate limit reached for model llama-3.1-8b-instant '
                b'in organization org_123 on tokens per day (TPD): Limit 100000, Used 100123"}}'
            ),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="test-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError) as excinfo:
        llm.generate_answer("hello", settings=settings)
    assert "rate limit" in str(excinfo.value).lower()
    assert "Model not found" not in str(excinfo.value)


def test_groq_invalid_api_key_is_reported_as_a_clear_error(monkeypatch):
    """A Groq 401 must name the fix (check the key), not dump a raw body.

    A wrong or revoked GROQ_API_KEY used to fall through to the generic
    "API request failed: <raw body>" branch, like the 403/1010 and 429
    cases did before they got their own actionable messages.
    """
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            401,
            "Unauthorized",
            {},
            BytesIO(b'{"error": {"message": "Invalid API key provided"}}'),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="bad-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.generate_answer("hello", settings=settings)


def test_generate_answer_uses_configured_llm_timeout(monkeypatch):
    from types import SimpleNamespace

    from src import llm

    captured = {}

    def fake_urlopen(request, timeout):
        captured["timeout"] = timeout
        return FakeHTTPResponse({"choices": [{"message": {"content": "answer"}}]})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="test-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
        llm_timeout=7,
    )

    assert llm.generate_answer("hello", settings=settings) == "answer"
    assert captured["timeout"] == 7


def test_groq_error_with_empty_body_names_the_http_status(monkeypatch):
    """An HTTP error with an empty body and no reason must not report None.

    A bare 500 from Groq (or a proxy) has no body to extract a message
    from and no reason string, so the generic branch formatted None
    into "API request failed: None", which says nothing about what
    happened. The HTTP status is the useful fact in that case.
    """
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            500,
            None,
            {},
            BytesIO(b""),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="test-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError) as excinfo:
        llm.generate_answer("hello", settings=settings)
    assert "HTTP 500" in str(excinfo.value)
    assert "None" not in str(excinfo.value)


def _ollama_settings():
    return SimpleNamespace(
        llm_provider="ollama",
        groq_api_key="",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )


def test_ollama_model_not_found_names_the_pull_command(monkeypatch):
    """An Ollama 404 must still point at `ollama pull` for the model."""
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "http://localhost:11434/api/chat",
            404,
            "Not Found",
            {},
            BytesIO(b'{"error": "model \'llama3.1\' not found"}'),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="Ollama model not found"):
        llm.generate_answer("hello", settings=_ollama_settings())


def test_ollama_error_mentioning_a_model_is_not_model_not_found(monkeypatch):
    """An Ollama error that merely mentions a model must not claim it is missing.

    A 400 such as "model requires more system memory" used to match the
    bare "model" substring check, so the user was told to pull a model
    that is already installed instead of seeing the real problem.
    """
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "http://localhost:11434/api/chat",
            400,
            "Bad Request",
            {},
            BytesIO(b'{"error": "model \'llama3.1\' requires more system memory"}'),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(RuntimeError) as excinfo:
        llm.generate_answer("hello", settings=_ollama_settings())
    assert "Ollama model not found" not in str(excinfo.value)
    assert "requires more system memory" in str(excinfo.value)


def test_compat_llm_invoke_tolerates_none_and_non_string_content():
    """A message with content=None (or a non-string content) must not crash .invoke().

    "\n\n".join raised a bare TypeError on None content, so one odd
    message — e.g. an empty/filtered reply passed back in — lost the
    whole chat turn instead of rendering as an empty block.
    """
    from src.llm import _CompatLLM

    captured = {}

    class _FakeClient:
        def generate(self, prompt):
            captured["prompt"] = prompt
            return "ok"

    llm = _CompatLLM(_FakeClient())
    response = llm.invoke(
        [
            SimpleNamespace(content="hello"),
            SimpleNamespace(content=None),
            SimpleNamespace(content=42),
            "plain string",
        ]
    )
    assert response.content == "ok"
    assert captured["prompt"] == "hello\n\n\n\n42\n\nplain string"


def test_extract_error_message_tolerates_non_dict_json():
    """A JSON error body that is not an object must not crash error reporting.

    A list or bare-string payload (from a proxy, or a provider that
    changed its error shape) used to raise AttributeError on .get
    inside _extract_error_message, escaping _post_json as a bare
    traceback instead of the clean "API request failed" error.
    """
    from src.llm import _extract_error_message

    assert _extract_error_message('["oops"]') == '["oops"]'
    assert _extract_error_message('"oops"') == '"oops"'
    assert _extract_error_message('{"error": {"message": "bad key"}}') == "bad key"
    assert _extract_error_message('{"error": "plain"}') == "plain"
    assert _extract_error_message("not json") == "not json"


def test_groq_error_with_list_body_is_a_clear_api_error(monkeypatch):
    """An HTTP error whose JSON body is a list must surface as an API error, not a traceback."""
    from src import llm

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            "https://api.groq.com/openai/v1/chat/completions",
            500,
            "Internal Server Error",
            {},
            BytesIO(b'["oops"]'),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="dummy",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    with pytest.raises(RuntimeError) as excinfo:
        llm.generate_answer("hello", settings=settings)
    assert "API request failed" in str(excinfo.value)
    assert '["oops"]' in str(excinfo.value)


def test_get_llm_client_strips_whitespace_from_provider():
    """A provider passed with surrounding spaces must still match.

    Config values are stripped at load, but a direct caller can pass
    " groq " (pasted, like .env values): without the strip it fell
    through to "Unsupported LLM provider" instead of matching.
    """
    from src.llm import get_llm_client

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="secret-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
    )

    groq = get_llm_client(settings, provider=" groq ")
    assert groq.provider == "groq"
    assert groq.model == "llama-3.1-8b-instant"

    ollama = get_llm_client(settings, provider=" Ollama ")
    assert ollama.provider == "ollama"
    assert ollama.model == "llama3.1"


def test_compat_llm_invoke_rejects_empty_message_list():
    """A None/empty message list must fail fast, not crash or bill an empty call.

    None used to crash "\\n\\n".join with a bare TypeError, and an empty
    list silently sent an empty prompt to the LLM instead of failing
    like answer_question does for a blank question.
    """
    from src.llm import _CompatLLM

    class _FakeClient:
        def generate(self, prompt):
            raise AssertionError("the LLM must not be called with no prompt")

    llm = _CompatLLM(_FakeClient())
    for bad in (None, []):
        with pytest.raises(ValueError, match="messages must not be empty"):
            llm.invoke(bad)


def test_compat_llm_invoke_rejects_bare_string_messages():
    """invoke("hello") must fail, not join the string's characters into a prompt.

    A bare string is iterable, so it used to reach generate() as
    "h\\n\\ne\\n\\nl..." — a garbage prompt billed as a real call.
    A plain string *inside* the list stays valid (see the test above).
    """
    from src.llm import _CompatLLM

    class _FakeClient:
        def generate(self, prompt):
            raise AssertionError("the LLM must not be called with a garbage prompt")

    llm = _CompatLLM(_FakeClient())
    for bad in ("hello", b"hello"):
        with pytest.raises(ValueError, match="messages must not be empty"):
            llm.invoke(bad)


def test_llm_client_generate_rejects_blank_prompt():
    """A blank prompt must fail fast, not be sent to the provider and billed.

    generate_answer("") — or an invoke() whose messages are all empty —
    used to send an empty prompt to Groq/Ollama, billing an API call
    that cannot be answered. A non-string prompt is truthy, so it
    passed any blank check and reached the provider as a JSON value.
    """
    from src.llm import LLMClient

    client = LLMClient(
        provider="groq",
        model="llama-3.1-8b-instant",
        base_url="https://example.invalid",
    )
    for bad in (None, "", "   ", 123):
        with pytest.raises(ValueError, match="prompt must not be empty"):
            client.generate(bad)


def test_compat_llm_invoke_rejects_all_empty_messages():
    """An invoke() whose messages are all empty must fail, not bill an empty call.

    The empty-list check above does not cover messages with empty
    content: joining them produced a blank prompt that the client
    sent to the provider.
    """
    from src.llm import LLMClient, _CompatLLM

    client = LLMClient(
        provider="groq",
        model="llama-3.1-8b-instant",
        base_url="https://example.invalid",
    )
    llm = _CompatLLM(client)
    with pytest.raises(ValueError, match="prompt must not be empty"):
        llm.invoke([SimpleNamespace(content=None), SimpleNamespace(content="  ")])


def test_llm_client_rejects_non_positive_limits():
    """A client built with max_tokens=0 or a negative timeout must fail fast.

    get_llm_client passes validated settings, but a direct caller
    could construct LLMClient(max_tokens=0) or timeout=-1 and only
    learn about it later as a confusing provider error.
    """
    from src.llm import LLMClient

    for kwargs in (
        {"max_tokens": 0},
        {"max_tokens": -5},
        {"max_tokens": 800.5},
        {"max_tokens": "800"},
        {"max_tokens": True},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": "60"},
        {"timeout": True},
    ):
        with pytest.raises(ValueError):
            LLMClient(
                provider="groq",
                model="llama-3.1-8b-instant",
                base_url="https://example.invalid",
                **kwargs,
            )


def test_get_llm_client_strips_model_key_and_base_url():
    """Padded model/key/base-URL settings must not reach the provider.

    The provider name is stripped, but the model, API key and Ollama
    base URL were passed through verbatim: a padded model name or key
    is rejected by the provider, and a padded base URL produced an
    invalid request URL.
    """
    from src.llm import get_llm_client

    settings = SimpleNamespace(
        llm_provider="groq",
        groq_api_key="  secret-key  ",
        groq_model="  llama-3.1-8b-instant  ",
        ollama_base_url="  http://localhost:11434/  ",
        ollama_llm_model="  llama3.1  ",
        llm_max_tokens=800,
        llm_timeout=60,
    )

    groq = get_llm_client(settings)
    assert groq.model == "llama-3.1-8b-instant"
    assert groq.api_key == "secret-key"

    ollama = get_llm_client(settings, provider="ollama")
    assert ollama.model == "llama3.1"
    assert ollama.base_url == "http://localhost:11434"


def test_get_llm_client_rejects_blank_model_key_and_base_url():
    """Blank/None model, key or base URL must fail fast, not at call time.

    A whitespace-only key passed the old truthiness check, a blank or
    None model built a client that only failed on the first call, and
    a None Ollama base URL crashed on .rstrip() with AttributeError.
    """
    from src.llm import MissingApiKeyError, get_llm_client

    base = dict(
        llm_provider="groq",
        groq_api_key="secret-key",
        groq_model="llama-3.1-8b-instant",
        ollama_base_url="http://localhost:11434",
        ollama_llm_model="llama3.1",
        llm_max_tokens=800,
        llm_timeout=60,
    )

    for bad_key in ("   ", "  your_groq_api_key_here  ", 123):
        with pytest.raises(MissingApiKeyError, match="GROQ_API_KEY"):
            get_llm_client(SimpleNamespace(**{**base, "groq_api_key": bad_key}))

    for bad_model in ("   ", None, 123):
        with pytest.raises(ValueError, match="LLM model must not be blank"):
            get_llm_client(SimpleNamespace(**{**base, "groq_model": bad_model}))
        with pytest.raises(ValueError, match="LLM model must not be blank"):
            get_llm_client(
                SimpleNamespace(**{**base, "ollama_llm_model": bad_model}),
                provider="ollama",
            )

    for bad_url in ("   ", None, 123, "///"):
        with pytest.raises(ValueError, match="Ollama base URL must not be blank"):
            get_llm_client(
                SimpleNamespace(**{**base, "ollama_base_url": bad_url}),
                provider="ollama",
            )
