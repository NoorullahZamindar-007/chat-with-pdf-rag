import hashlib
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_document_id(file_path: str) -> str:
    """Generate a stable ID from the file bytes, not from the file name."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_directories(*paths: Path | str) -> None:
    """Create project storage folders; custom paths keep app.py compatible."""
    if not paths:
        paths = (
            PROJECT_ROOT / "data" / "uploads",
            PROJECT_ROOT / "data" / "processed",
            PROJECT_ROOT / "vector_db",
        )

    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def embedding_key(settings) -> str:
    """Keep Chroma collections separate when embedding or chunk settings change.

    Lives here instead of app.py so the test suite can import it without
    Streamlit: app.py imports streamlit at module level, which used to make
    the embedding-key test fail in any environment without streamlit
    installed even though the function itself is pure.
    """
    # Normalise exactly as get_embedding_function does (case-insensitive,
    # underscores as dashes): "Ollama" and "ollama" must key the same
    # collection, or switching capitalisation orphans the first one and
    # the key names a model that is not being used. "huggingface" is the
    # same Sentence-Transformers model under its other name, so it keys
    # identically too.
    # get_embedding_function also strips surrounding whitespace, so a
    # padded " ollama " must key the same collection here too.
    # get_embedding_function rejects a non-string/unknown provider with
    # a clear error, but this key builder crashed on .strip() for a
    # non-string provider and happily keyed a collection for an unknown
    # or blank one (":sentence-model:...") that no embedding function
    # would ever open. Reject the same values the same way, before a
    # collection name is minted from them.
    raw_provider = settings.embedding_provider
    if not isinstance(raw_provider, str) or not raw_provider.strip():
        raise ValueError(
            "Unsupported embedding provider. Use 'sentence-transformers', 'huggingface' or 'ollama'."
        )
    provider = raw_provider.strip().lower().replace("_", "-")
    if provider == "huggingface":
        provider = "sentence-transformers"
    if provider not in {"sentence-transformers", "ollama"}:
        raise ValueError(
            "Unsupported embedding provider. Use 'sentence-transformers', 'huggingface' or 'ollama'."
        )
    model = (
        settings.ollama_embed_model
        if provider == "ollama"
        else settings.sentence_transformer_model
    )
    # A missing/blank model keyed "ollama:None:..." / "ollama::...",
    # naming a collection for a model that is not being used; the
    # embedding call itself would fail later with a backend error.
    if not isinstance(model, str) or not model.strip():
        raise ValueError("embedding model must not be blank.")
    # Strip like the provider above: config values are stripped at
    # load, but a padded model from a direct caller keyed
    # "ollama: nomic-embed-text :...", orphaning the collection the
    # same model unpadded had already indexed.
    return f"{provider}:{model.strip()}:chunk-{settings.chunk_size}:overlap-{settings.chunk_overlap}"


def document_collection_name(document_id: str, settings) -> str:
    from src.vector_store import collection_name_for_hash

    return collection_name_for_hash(document_id, embedding_key(settings))


def format_source_pages(pages: list[int]) -> str:
    # A None list used to crash set(None) with a bare TypeError; the
    # individual entries are already tolerated (None entries are
    # dropped below), so reject a missing list with a clear error
    # instead of the raw TypeError.
    if pages is None:
        raise ValueError("pages must not be None.")
    # A bare page number (a single-chunk answer's source_pages
    # serialised as 4, not [4]) used to crash the set comprehension
    # below with a bare TypeError; the eval loader already treats a
    # bare numeric source_pages as one page, so do the same here.
    # The bare float/bool shapes (4.0 from a JSON retriever, True)
    # crashed the same way: wrap them too and let the filter below
    # keep the integral float / drop the bool, like _unique_ints.
    # A string is not a page list either: "12" iterated character by
    # character and silently cited no pages.
    if isinstance(pages, (int, float)):
        pages = [pages]
    elif isinstance(pages, (str, bytes)):
        raise ValueError("pages must be a list of page numbers.")
    # Retrieval returns pages in relevance order with repeats (one per
    # matching chunk), so sort and dedupe for a readable citation list.
    # A None or non-int entry (from a JSON retriever, for example) used
    # to crash sorted() with TypeError; drop it instead of losing the
    # whole citation list. A negative entry is not a page either: the
    # rest of the pipeline (_source_page, _display_page, _unique_ints)
    # already rejects negatives, but this list kept them and cited
    # "page -1" to the user.
    # Filter before set(): an unhashable entry (a list/dict page from a
    # JSON retriever) crashed set(pages) with TypeError before the
    # isinstance filter below could drop it like the other non-ints.
    # An integral float (3.0 from a JSON retriever) is a page
    # everywhere else in the pipeline (_unique_ints, _source_page,
    # _result_page_number all keep it), but the int-only filter here
    # dropped it, so a cited chunk vanished from the citation list.
    # Keep finite integral floats as ints; non-integral/non-finite
    # floats are still not pages.
    unique_pages = sorted(
        {
            int(page)
            for page in pages
            if not isinstance(page, bool)
            and isinstance(page, (int, float))
            # isfinite() on a huge int raises OverflowError; ints are
            # finite by definition, so only floats need the check.
            and (isinstance(page, int) or math.isfinite(page))
            and int(page) == page
            and page >= 0
        }
    )
    if not unique_pages:
        return "No source pages"
    label = "page" if len(unique_pages) == 1 else "pages"
    return f"{label} {', '.join(str(page) for page in unique_pages)}"
