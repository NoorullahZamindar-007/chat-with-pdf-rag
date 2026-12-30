import http.client
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from src.config import Settings, get_settings
from src.logger import get_logger

logger = get_logger(__name__)


class MissingApiKeyError(RuntimeError):
    """Raised when a cloud LLM is selected without its required API key."""


@dataclass(frozen=True)
class LLMClient:
    provider: str
    model: str
    base_url: str
    api_key: str = ""
    max_tokens: int = 800
    timeout: int = 60

    def __post_init__(self):
        # get_llm_client passes validated settings, but a direct caller
        # can construct LLMClient(max_tokens=0) or timeout=-1 and only
        # learn about it later as a confusing provider error; fail fast
        # here like the config validation does at startup. A bool is not
        # a limit (True is int 1), and a NaN timeout would hang or fail
        # inside the request instead of here.
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
        ):
            raise ValueError(
                f"max_tokens must be a positive integer, got {self.max_tokens!r}."
            )
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError(f"timeout must be a positive number, got {self.timeout!r}.")

    def generate(self, prompt: str) -> str:
        # A blank prompt (from generate_answer("") or an invoke()
        # whose messages are all empty) used to be sent to the
        # provider and billed as an API call that cannot be answered;
        # there is no prompt to answer, so fail fast like
        # _CompatLLM.invoke does for an empty message list. A
        # non-string prompt is truthy, so it passed any blank check
        # and reached the provider as a JSON value it rejects.
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must not be empty.")
        if self.provider == "groq":
            return _generate_with_groq(self, prompt)
        if self.provider == "ollama":
            return _generate_with_ollama(self, prompt)
        raise ValueError("Unsupported LLM provider. Use 'groq' or 'ollama'.")


@dataclass(frozen=True)
class _LLMResponse:
    content: str


def _message_text(message: Any) -> str:
    # A message with content=None (an empty/filtered reply passed back
    # in, or a hand-built message) used to crash "\n\n".join with a
    # bare TypeError; coerce it like _response_text does on the way
    # out, so one odd message cannot lose the whole chat turn. A
    # message with no content attribute at all keeps the old str()
    # fallback; only an explicit None renders as an empty block.
    content = getattr(message, "content", None)
    if content is None:
        return "" if hasattr(message, "content") else str(message)
    return content if isinstance(content, str) else str(content)


class _CompatLLM:
    """Tiny LangChain-like wrapper so the existing RAG chain can call .invoke()."""

    def __init__(self, client: LLMClient):
        self.client = client

    def invoke(self, messages: list[Any]) -> _LLMResponse:
        # A bare string is iterable, so invoke("hello") used to join its
        # characters into "h\n\ne\n\nl..." and send that garbage prompt
        # to the LLM as a billed call; a string is not a message list.
        # (A plain string *inside* the list stays valid — _message_text
        # renders it as one block, see the test above.)
        if isinstance(messages, (str, bytes)) or not messages:
            raise ValueError("messages must not be empty.")
        prompt = "\n\n".join(_message_text(message) for message in messages)
        return _LLMResponse(content=self.client.generate(prompt))


def _clean_client_setting(value: Any, name: str) -> str:
    """Return a model/base-URL setting stripped, rejecting a blank one.

    The provider above is stripped and the embedding model is stripped
    in get_embedding_function, but the LLM model and Ollama base URL
    were passed through verbatim: a padded " llama3.1 " was sent to
    the provider as the model name (and rejected there), a blank/None
    model built a client that only failed at the first call, and a
    None base URL crashed here on .rstrip() with a bare
    AttributeError. Fail fast with a clear error instead.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be blank.")
    return value.strip()


def get_llm_client(settings: Settings | None = None, provider: str | None = None) -> LLMClient:
    """Build the configured LLM client without hardcoding or printing secrets."""
    settings = settings or get_settings()
    # Config values are stripped at load, but a direct caller can pass
    # " groq " (pasted, like .env values): without the strip it fell
    # through to "Unsupported LLM provider" instead of matching.
    # A non-string provider (an int from a config dict, or a settings
    # value that never loaded) used to crash .strip() with a bare
    # AttributeError instead of that clear error; reject it the same way.
    # Only an omitted (None) provider means "use the configured one":
    # an explicit ""/False/0 used to fall through `provider or ...`
    # and silently build the configured client — potentially sending
    # the prompt to cloud Groq when the caller passed no provider at
    # all — while a whitespace-only "   " correctly raised below.
    raw_provider = settings.llm_provider if provider is None else provider
    if not isinstance(raw_provider, str):
        raise ValueError("Unsupported LLM provider. Use 'groq' or 'ollama'.")
    selected = raw_provider.strip().lower()
    max_tokens = getattr(settings, "llm_max_tokens", 800)
    timeout = getattr(settings, "llm_timeout", 60)

    if selected == "groq":
        # Groq is cloud-based and fast. It needs an API key, which must stay secret.
        # Strip the key like the provider: a padded key was sent verbatim
        # in the Authorization header and rejected as invalid, and a
        # whitespace-only (or padded placeholder) key passed the old
        # truthiness check and failed the same confusing way at call time.
        raw_api_key = settings.groq_api_key
        api_key = raw_api_key.strip() if isinstance(raw_api_key, str) else ""
        if not api_key or api_key == "your_groq_api_key_here":
            raise MissingApiKeyError("GROQ_API_KEY is missing. Add it to .env or choose Ollama.")
        return LLMClient(
            provider="groq",
            model=_clean_client_setting(settings.groq_model, "LLM model"),
            base_url="https://api.groq.com/openai/v1/chat/completions",
            api_key=api_key,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    if selected == "ollama":
        # Ollama runs locally, so prompts stay private on your machine.
        base_url = _clean_client_setting(
            settings.ollama_base_url, "Ollama base URL"
        ).rstrip("/")
        if not base_url:
            raise ValueError("Ollama base URL must not be blank.")
        return LLMClient(
            provider="ollama",
            model=_clean_client_setting(settings.ollama_llm_model, "LLM model"),
            base_url=base_url,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    raise ValueError("Unsupported LLM provider. Use 'groq' or 'ollama'.")


def generate_answer(prompt: str, settings: Settings | None = None) -> str:
    """Generate one answer with the configured provider."""
    return get_llm_client(settings).generate(prompt)


def get_llm(settings: Settings, provider: str | None = None):
    """Compatibility helper for the existing Streamlit RAG chain."""
    return _CompatLLM(get_llm_client(settings, provider=provider))


def _post_json(url: str, payload: dict, headers: dict | None, timeout: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "chat-with-pdf-rag/1.0",
        **(headers or {}),
    }
    request = urllib.request.Request(
        url,
        data=data,
        headers=request_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        # An empty error body with no reason used to report
        # "API request failed: None"; fall back to the HTTP status so
        # the message always names something about what happened.
        message = _extract_error_message(body) or exc.reason or f"HTTP {exc.code}"
        # Check the specific status codes first: Groq's 429 body names
        # the model ("Rate limit reached for model llama-3.1-8b-instant
        # ..."), so a "model" substring check before the 429 branch
        # misreported rate limits as "Model not found" and told the
        # user to check the model instead of waiting and retrying. The
        # model check below is therefore 404-only.
        if exc.code == 401:
            # A wrong or revoked key otherwise fell through to the
            # generic branch, which only repeats Groq's raw body; name
            # the fix (check the key in .env) like the 403/429 branches do.
            raise RuntimeError(
                "API request failed: Groq rejected the API key (HTTP 401). "
                "Check GROQ_API_KEY in .env and retry."
            ) from exc
        if exc.code == 403 and "1010" in message:
            raise RuntimeError(
                "API request failed: Groq rejected this request with 403/error 1010. "
                "Check your deployed GROQ_API_KEY secret and retry."
            ) from exc
        if exc.code == 429:
            raise RuntimeError(
                "API request failed: Groq rate limit reached (HTTP 429). "
                "Wait a moment and retry, or reduce request frequency."
            ) from exc
        if exc.code == 404:
            raise RuntimeError(f"Model not found or unavailable: {message}") from exc
        raise RuntimeError(f"API request failed: {message}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"API request failed: {exc.reason}") from exc
    except (http.client.HTTPException, OSError) as exc:
        # A truncated or dropped response mid-read (IncompleteRead,
        # ConnectionResetError) is not a URLError, so without this it
        # escaped as a bare http.client/OSError traceback and the app
        # could only report an "Unknown error" instead of the real cause.
        raise RuntimeError(f"API request failed: {exc}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        # A non-UTF-8 body raises UnicodeDecodeError inside .decode(),
        # before json.loads is ever reached — without this it escaped
        # as a bare traceback and the app could only say "Unknown error".
        raise RuntimeError("API request failed: response was not valid UTF-8/JSON.") from exc


def _extract_error_message(body: str) -> str:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body.strip()
    # A JSON error body need not be an object: a list or bare-string
    # payload (from a proxy, or a provider that changed its error
    # shape) used to crash here on .get with AttributeError, escaping
    # _post_json as a bare traceback instead of the clean API error
    # the caller reports. Return the raw body, as for non-JSON text.
    if not isinstance(payload, dict):
        return body.strip()
    error = payload.get("error", payload)
    if isinstance(error, dict):
        return str(error.get("message", error))
    return str(error)


def _generate_with_groq(client: LLMClient, prompt: str) -> str:
    logger.info("LLM answer started: provider=groq model=%s", client.model)
    payload = {
        "model": client.model,
        "messages": [{"role": "user", "content": prompt}],
        # temperature=0 reduces random answers, which is safer for RAG.
        "temperature": 0,
        # Keep output bounded so answers stay concise and API cost stays predictable.
        "max_tokens": client.max_tokens,
    }
    try:
        response = _post_json(
            client.base_url,
            payload,
            {"Authorization": f"Bearer {client.api_key}"},
            client.timeout,
        )
        answer = response["choices"][0]["message"]["content"].strip()
    # A null content (e.g. a filtered/empty reply) makes .strip() raise
    # AttributeError, which used to escape as a bare AttributeError
    # instead of the clean "unexpected response" error below.
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        logger.exception("LLM answer failed")
        raise RuntimeError("API request failed: Groq returned an unexpected response.") from exc
    except Exception:
        logger.exception("LLM answer failed")
        raise
    logger.info("LLM answer completed: provider=groq model=%s", client.model)
    return answer


def _generate_with_ollama(client: LLMClient, prompt: str) -> str:
    logger.info("LLM answer started: provider=ollama model=%s", client.model)
    payload = {
        "model": client.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": client.max_tokens,
        },
    }
    try:
        response = _post_json(f"{client.base_url}/api/chat", payload, None, client.timeout)
    except RuntimeError as exc:
        logger.exception("LLM answer failed")
        message = str(exc)
        if "connection refused" in message.lower() or "actively refused" in message.lower():
            raise RuntimeError(
                f"Ollama server is not running at {client.base_url}. Start it with: ollama serve"
            ) from exc
        if "model not found" in message.lower():
            # Only the 404 path in _post_json reports "Model not found":
            # a bare "model" substring matched any error mentioning a
            # model (e.g. a 400 "model requires more system memory") and
            # told the user to pull a model that is already installed,
            # hiding the real problem. Other model-mentioning errors now
            # fall through to the generic re-raise below with their own
            # message intact.
            raise RuntimeError(f"Ollama model not found. Pull it with: ollama pull {client.model}") from exc
        raise

    try:
        answer = response["message"]["content"].strip()
    except (KeyError, TypeError, AttributeError) as exc:  # None content: see Groq path above.
        logger.exception("LLM answer failed")
        raise RuntimeError("API request failed: Ollama returned an unexpected response.") from exc
    logger.info("LLM answer completed: provider=ollama model=%s", client.model)
    return answer
