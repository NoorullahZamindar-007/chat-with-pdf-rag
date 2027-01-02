import math
from typing import Any

from src.config import get_settings
from src.logger import get_logger
from src.vector_store import get_vector_store

logger = get_logger(__name__)

# Metadata filtering matters because one Chroma collection may contain many PDFs.
# Filtering by document_id prevents chunks from another uploaded PDF leaking into
# the current answer context.


def _normalised_id(value: Any, name: str) -> str:
    """Return an id as the non-blank string the index stores.

    The chunker coerces a scalar document_id to a stripped string
    before indexing (123 is stored as "123"), so filtering on the
    raw int — or on a padded " abc " — matched nothing and the user
    got the generic "not found" answer. Normalise the same way
    here; a bool/list/dict is not an id at all.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{name} must not be blank.")
    # A non-finite float stringified to "inf"/"nan": the chunker
    # already falls back for such a document_id instead of indexing
    # under it, so filtering on "inf" matched nothing and returned
    # the generic "not found" answer instead of naming the bad id.
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must not be blank.")
    normalised = str(value).strip()
    if not normalised:
        raise ValueError(f"{name} must not be blank.")
    return normalised


def _result_page_number(metadata: dict) -> int | None:
    """Return a retrieved chunk's page, or None when it has no real page.

    The two keys are written by different paths (chunk_pdf_pages adds
    "page", the chunker stores "page_number"), and a JSON retriever
    can carry both with one unset: metadata {"page_number": None,
    "page": 5} used to report page_number=None because dict.get only
    falls back when the key is absent, even though rag_chain and the
    chat renderer already recover the real page from the same
    metadata. A blank/bool/non-numeric page_number shadowed it the
    same way (True was even reported as the page). Try each key
    until one parses as a page, like rag_chain._doc_page; a valid
    "page_number" still wins when both are present.
    """
    for raw in (metadata.get("page_number"), metadata.get("page")):
        if isinstance(raw, bool):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        number = int(value)
        if number == value and number >= 0:
            return number
    return None


def retrieve_relevant_chunks(
    question: str,
    collection_name: str,
    document_id: str,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve top matching chunks for one PDF document."""
    # A non-string question (e.g. 123) is truthy, so it passed the
    # blank check above and then crashed on .strip() with a bare
    # AttributeError; reject it with the same clear error.
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be blank.")
    # A string top_k used to raise a bare TypeError from the comparison
    # below, and a float (5.5) passed straight through to Chroma, which
    # expects an int count; reject both here like the other bad values.
    # A bool is not a count either (True is int 1).
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
    # A blank document_id used to filter on an empty id, match nothing
    # and return [] with no error — the user got the generic "not
    # found" answer instead of a clear failure.
    # None is worse: it reached Chroma as filter={"document_id": None}
    # and failed deep in the backend with "Expected where value to be
    # a str, int, float, or operator expression, got None". This path
    # retrieves chunks for one PDF, so a missing id is a caller error,
    # unlike retrieve_documents where None means "search everything".
    if document_id is None:
        raise ValueError("document_id must not be None.")
    document_id = _normalised_id(document_id, "document_id")
    # A blank collection name is the same mistake one level up: Chroma
    # rejects it deep in the backend with a confusing error, so fail
    # here like the document_id check above, before any backend call.
    collection_name = _normalised_id(collection_name, "collection_name")
    logger.info("Retrieval started: collection=%s document_id=%s", collection_name, document_id)
    vector_store = get_vector_store(collection_name)
    metadata_filter = {"document_id": document_id}

    try:
        if hasattr(vector_store, "similarity_search_with_relevance_scores"):
            pairs = vector_store.similarity_search_with_relevance_scores(
                question,
                k=top_k,
                filter=metadata_filter,
            )
        elif hasattr(vector_store, "similarity_search_with_score"):
            pairs = vector_store.similarity_search_with_score(
                question,
                k=top_k,
                filter=metadata_filter,
            )
        else:
            docs = vector_store.similarity_search(question, k=top_k, filter=metadata_filter)
            pairs = [(doc, None) for doc in docs]
    except Exception:
        logger.exception("Retrieval failed")
        raise

    results: list[dict] = []
    for doc, score in pairs:
        # Plain-dict chunks (from a JSON retriever) carry their text
        # under "page_content"/"text" keys and their metadata under
        # "metadata", not attributes: getattr on a dict returned "" for
        # the text and {} for the metadata, so the chunk reached the
        # LLM as an empty block with no page — the same tolerance the
        # prompt builder and the chat renderer already apply.
        if isinstance(doc, dict):
            raw_metadata = doc.get("metadata") or {}
            candidates = (doc.get("page_content"), doc.get("text"))
        else:
            raw_metadata = getattr(doc, "metadata", None) or {}
            candidates = (
                getattr(doc, "page_content", None),
                getattr(doc, "text", None),
            )
        # An unset page_content must not shadow a real text: a JSON
        # chunk serialising both keys with page_content=None (or
        # blank, or a stray number) beside text="..." used to reach
        # the LLM as an empty block, because dict.get/getattr only
        # fall back when the key/attribute is absent — the same
        # shadowing rag_chain._chunk_text now guards. A real
        # page_content still wins when both are set.
        text = next(
            (
                candidate
                for candidate in candidates
                if isinstance(candidate, str) and candidate.strip()
            ),
            "",
        )
        # A retrieved chunk can also carry a non-dict metadata value
        # (a stray string from a JSON retriever, for example); dict()
        # on it raises ValueError/TypeError and loses the whole
        # retrieval, so treat it as no metadata instead — the same
        # tolerance the chunker, the prompt builder and the chat
        # renderer already apply to non-dict metadata.
        metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
        results.append(
            {
                "text": text,
                "page_number": _result_page_number(metadata),
                "similarity_score": score,
                "metadata": metadata,
            }
        )
    logger.info("Retrieval completed: collection=%s document_id=%s chunks=%s", collection_name, document_id, len(results))
    return results


def retrieve_documents(
    vector_store: Any,
    question: str,
    k: int | None = None,
    document_id: str | None = None,
) -> list[Any]:
    """Compatibility helper for the Streamlit RAG chain.

    Pass document_id to scope the search to one PDF: without it the
    helper searched the whole collection, so chunks from another
    uploaded PDF could leak into the answer context.
    """
    # The main retrieval path rejects blank questions and non-positive k,
    # but this helper passed them straight through: a blank question
    # wasted an embedding call and failed deep in the vector store, and
    # k=0 was silently swallowed by the `k or settings.top_k` fallback
    # instead of erroring like top_k=0 does above.
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be blank.")
    # Same non-integer hole as top_k above: a string k raised a bare
    # TypeError from the comparison, and a float passed through to the
    # vector store, which expects an int count.
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k <= 0):
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    # A blank document_id is falsy, so the filter below became None
    # and the helper silently searched the whole collection — chunks
    # from other PDFs leaking into the answer, defeating the scoping
    # this helper promises. Only an omitted (None) id means "search
    # everything".
    if document_id is not None:
        document_id = _normalised_id(document_id, "document_id")
    # A missing store used to fail deep in similarity_search with a
    # bare AttributeError ("'NoneType' object has no attribute
    # 'similarity_search'") — the same caller mistake as a blank
    # question, so fail the same way, before any backend call.
    if vector_store is None:
        raise ValueError("vector_store must not be None.")
    settings = get_settings()
    logger.info("Retrieval started")
    try:
        docs = vector_store.similarity_search(
            question,
            k=k or settings.top_k,
            filter={"document_id": document_id} if document_id else None,
        )
    except Exception:
        logger.exception("Retrieval failed")
        raise
    logger.info("Retrieval completed: chunks=%s", len(docs))
    return docs
