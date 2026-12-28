from src.config import Settings, get_settings


def _model_name(value) -> str:
    """Return the embedding model name stripped, rejecting a blank one.

    embedding_key already rejects a missing/blank model instead of
    keying a collection for it; without the same check here the blank
    name reached the backend and failed there with a confusing error,
    and a non-string crashed on .strip() below.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("embedding model must not be blank.")
    return value.strip()


def get_embedding_function(settings: Settings | None = None, provider: str | None = None):
    """Create the embedding model selected in .env.

    Embeddings turn text chunks into numeric vectors. Similar meanings land near 
    each other, which lets Chroma retrieve PDF chunks relevant to a question.
    """
    settings = settings or get_settings()
    # Config values are stripped at load, but a direct caller can pass
    # " ollama " (pasted, like .env values): without the strip it fell
    # through to "Unsupported embedding provider" instead of matching.
    # A non-string provider (an int from a config dict, or a settings
    # value that never loaded) used to crash .strip() with a bare
    # AttributeError instead of that clear error; reject it the same way.
    # Only an omitted (None) provider means "use the configured one":
    # an explicit ""/False/0 used to fall through `provider or ...`
    # and silently build the configured embedding function, while a
    # whitespace-only "   " correctly raised below (same fix as
    # get_llm_client).
    raw_provider = settings.embedding_provider if provider is None else provider
    if not isinstance(raw_provider, str):
        raise ValueError(
            "Unsupported embedding provider. Use 'sentence-transformers', 'huggingface' or 'ollama'."
        )
    selected = raw_provider.strip().lower().replace("_", "-")

    if selected in {"sentence-transformers", "huggingface"}:
        try: 
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "SentenceTransformer embeddings need langchain-huggingface. "  
                "Run: pip install -r requirements.txt" 
            ) from exc

        # Strip like the provider above (and like embedding_key keys
        # it): a padded model name is not a model the backend can
        # load, and keying the stripped name while loading the padded
        # one would name a collection for a model not being used.
        return HuggingFaceEmbeddings(
            model_name=_model_name(settings.sentence_transformer_model)
        )

    if selected == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "Ollama embeddings need langchain-ollama. Run: pip install -r requirements.txt"
            ) from exc 

        return OllamaEmbeddings(
            model=_model_name(settings.ollama_embed_model),
            base_url=settings.ollama_base_url,
        )

    raise ValueError(
        "Unsupported embedding provider. Use 'sentence-transformers', 'huggingface' or 'ollama'."
    )
