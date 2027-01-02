"""Persistent Chroma vector-store helpers.

Manual check after installing requirements:

    from src.chunker import chunk_pages
    from src.pdf_loader import extract_pdf_pages
    from src.utils import generate_document_id
    from src.vector_store import add_chunks_to_vector_store
    from src.retriever import retrieve_relevant_chunks

    path = "data/uploads/example.pdf"
    document_id = generate_document_id(path)
    chunks = chunk_pages(extract_pdf_pages(path, document_id))
    add_chunks_to_vector_store(chunks, "pdf_docs")
    print(retrieve_relevant_chunks("What is this about?", "pdf_docs", document_id))
"""

import hashlib
import math
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.embeddings import get_embedding_function
from src.logger import get_logger

logger = get_logger(__name__)

# A vector database stores embedding vectors plus the original chunk metadata so
# we can retrieve matching PDF text later and still know which PDF/page it came from.


def collection_name_for_hash(file_hash: str, embedding_key: str = "") -> str:
    """Create a stable Chroma collection name from a PDF hash."""
    # A None or non-string hash used to crash on the slice below with
    # a bare TypeError, and an empty hash produced the degenerate name
    # "pdf_"; a hash is the collection's identity, so require a real
    # one like the retriever requires a real document_id.
    if not isinstance(file_hash, str) or not file_hash.strip():
        raise ValueError("file_hash must be a non-empty string.")
    name = f"pdf_{file_hash.strip()[:16]}"
    if not embedding_key:
        return name
    suffix = hashlib.sha1(embedding_key.encode("utf-8")).hexdigest()[:8]
    return f"{name}_{suffix}"


def _normalised_collection_name(collection_name: Any) -> str:
    """Return a collection name as the non-blank string Chroma stores.

    Mirrors retriever._normalised_id, which strips a padded name
    before lookup: indexing under " pdf_docs " used to pass the old
    blank check verbatim and fail deep in Chroma (whose collection
    names cannot contain spaces), while retrieval of the same padded
    name stripped it and worked — so the write and read paths
    disagreed on the collection's identity. A bool/list/dict is not a
    name at all and likewise reached the backend (or, with Chroma
    uninstalled, escaped as the missing-dependency error) instead of
    failing here; a scalar int/float coerces like the retriever's.
    """
    if isinstance(collection_name, bool) or not isinstance(
        collection_name, (str, int, float)
    ):
        raise ValueError("collection_name must not be blank.")
    # A non-finite float stringified to "inf"/"nan", minting (or
    # opening) a collection under that name while the retriever now
    # rejects the same value, so write and read disagreed again.
    if isinstance(collection_name, float) and not math.isfinite(collection_name):
        raise ValueError("collection_name must not be blank.")
    normalised = str(collection_name).strip()
    if not normalised:
        raise ValueError("collection_name must not be blank.")
    return normalised


def get_vector_store(
    collection_name: str,
    embedding_function: Any | None = None,
    persist_directory: str | Path | None = None,
):
    """Open a local persistent Chroma collection."""
    # A blank collection name used to fail deep in Chroma with a
    # confusing backend error (or, with Chroma uninstalled, escape as
    # the missing-dependency error below); fail here like the retriever
    # already does, before any backend call. This also guards
    # add_chunks_to_vector_store and delete_collection, which open the
    # collection through here.
    collection_name = _normalised_collection_name(collection_name)
    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise RuntimeError("Chroma needs langchain-chroma. Run: pip install -r requirements.txt") from exc

    settings = get_settings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function or get_embedding_function(settings),
        persist_directory=str(persist_directory or settings.chroma_persist_dir),
    )


def delete_collection(collection_name: str) -> None:
    """Delete a whole Chroma collection (and its stored chunks) from disk.

    Each uploaded PDF gets its own collection, so when a new PDF
    replaces the indexed one the old collection must go too — without
    this, every distinct PDF ever uploaded leaves a collection on disk
    with no cleanup path. Raises if the backend cannot delete it
    (including when the collection does not exist); callers that clean
    up opportunistically should catch that themselves.
    """
    # Normalise before logging too, so the log names the collection
    # actually deleted, not the padded value the caller passed.
    collection_name = _normalised_collection_name(collection_name)
    store = get_vector_store(collection_name)
    store.delete_collection()
    logger.info("Collection deleted: collection=%s", collection_name)


def _chunk_text(chunk: Any) -> str:
    # Plain-dict chunks (from a JSON retriever) carry their text under
    # "page_content"/"text" keys, not attributes: getattr on a dict
    # returned "" for both, so the chunk was skipped as empty and never
    # indexed — the same tolerance the retriever and the prompt builder
    # already apply.
    if isinstance(chunk, dict):
        candidates = (chunk.get("page_content"), chunk.get("text"))
    else:
        candidates = (getattr(chunk, "text", None), getattr(chunk, "page_content", None))
    # A non-string text (an int page number passed as text, for
    # example) is truthy, so it passed the empty check in the callers
    # and reached Chroma's add_texts, which expects strings and fails
    # deep in the backend; treat it as no text, like clean_text does.
    # An unset first key must not shadow a real second one either: a
    # JSON chunk carrying page_content=None beside text="..." (or an
    # object with text="" beside a real page_content) used to be
    # skipped as empty and never indexed, because dict.get/getattr
    # only fall back when the key/attribute is absent — the same
    # shadowing rag_chain._chunk_text now guards. Try each key until
    # one carries non-blank text; precedence is otherwise unchanged.
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            return raw
    return ""


def _chunk_metadata(chunk: Any) -> dict:
    # A chunk can carry a non-dict metadata value (a stray string from
    # a JSON retriever, for example); dict() on it raises
    # ValueError/TypeError and loses the whole index batch, so treat
    # it as no metadata instead — the same tolerance the retriever
    # and the chat renderer already apply to non-dict metadata.
    # Plain-dict chunks carry theirs under the "metadata" key.
    if isinstance(chunk, dict):
        raw = chunk.get("metadata") or {}
    else:
        raw = getattr(chunk, "metadata", None) or {}
    if not isinstance(raw, dict):
        return {}
    # Chroma metadata values must be scalars (str/int/float/bool)
    # under string keys: a None/list/dict value from a JSON chunk
    # (e.g. {"tags": ["a"], "note": None}) used to reach add_texts
    # verbatim and fail the whole index batch deep in the backend,
    # even though the chunk's text and id were fine. Drop entries
    # Chroma cannot store — including non-finite floats, which are
    # not usable filter values — and keep the scalar entries that
    # retrieval actually filters/cites on.
    return {
        key: value
        for key, value in raw.items()
        if isinstance(key, str)
        and isinstance(value, (str, int, float, bool))
        and not (isinstance(value, float) and not math.isfinite(value))
    }


def _normalised_chunk_id(raw: Any) -> str | None:
    """Return a chunk id as a non-blank string, or None if it is not one.

    Mirrors chunker._page_label / retriever._normalised_id: scalar ids
    coerce to their stripped string form, anything else is not an id.
    """
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    # A non-finite float stringified to "inf"/"nan" and was stored as
    # the chunk id, colliding every such chunk into one id the
    # in-batch dedupe then dropped; fall back like other non-ids.
    if isinstance(raw, float) and not math.isfinite(raw):
        return None
    label = str(raw).strip()
    return label or None


def _chunk_id(chunk: Any, fallback: str) -> str:
    # A non-string chunk_id (a list/dict from a JSON retriever) used to
    # crash the in-batch dedupe on `chunk_id in seen` with a bare
    # "unhashable type" TypeError and lose the whole index batch, an
    # int id reached Chroma's add_texts (which expects string ids),
    # and a padded/blank id was stored verbatim so it never matched
    # the id a later re-index computed. Normalise like the chunker
    # normalises document_id, falling back to the metadata copy and
    # then to the generated fallback id.
    if isinstance(chunk, dict):
        raw = chunk.get("chunk_id")
    else:
        raw = getattr(chunk, "chunk_id", None)
    return (
        _normalised_chunk_id(raw)
        or _normalised_chunk_id(_chunk_metadata(chunk).get("chunk_id"))
        or fallback
    )


def _existing_ids(vector_store: Any, ids: list[str]) -> set[str]:
    """Ask Chroma which IDs already exist; fail loudly if the backend cannot check."""
    try:
        existing = vector_store.get(ids=ids)
        # A backend reply that is not a dict (a bare list, for example)
        # used to escape .get as a bare AttributeError instead of the
        # loud error below, so the failure surfaced later as a
        # confusing duplicate-ID error instead of the real Chroma
        # problem. Parse inside the try so any malformed reply fails
        # the same way a failed get does.
        return set(existing.get("ids", []) or [])
    except Exception as exc:
        # Returning an empty set here used to make callers treat every
        # chunk as new and re-add them, so a transient backend/read
        # failure surfaced later as a confusing duplicate-ID error
        # instead of the real Chroma problem. A get on a new/empty
        # collection returns {"ids": []}, not an error, so raising only
        # fires on a genuine backend failure.
        raise RuntimeError("Could not check existing chunk IDs in Chroma.") from exc


def _add_texts_in_batches(vector_store: Any, texts: list[str], metadatas: list[dict], ids: list[str], batch_size: int) -> None:
    """Add texts in small batches so local embedding servers are not overloaded."""
    batch_size = max(1, batch_size)
    total = len(ids)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        vector_store.add_texts(
            texts=texts[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )
        if hasattr(vector_store, "persist"):
            vector_store.persist()
        logger.info("Embedding batch completed: chunks=%s/%s", end, total)
def add_chunks_to_vector_store(chunks, collection_name: str) -> list[str]:
    """Store chunk text, metadata, and IDs in Chroma, skipping existing chunk IDs."""
    # Materialise once: a generator was exhausted by the ID pass below
    # and then zip(..., strict=True) raised a bare ValueError.
    chunks = list(chunks or [])
    if not chunks:
        raise ValueError("No chunks were provided to store.")

    # Normalise here as well as in get_vector_store: the fallback
    # chunk IDs and logs below are built from this name, and a padded
    # name would mint " pdf_docs _0" IDs that a later unpadded
    # re-index would not recognise as the same chunks.
    collection_name = _normalised_collection_name(collection_name)
    vector_store = get_vector_store(collection_name)
    ids = [_chunk_id(chunk, f"{collection_name}_{index}") for index, chunk in enumerate(chunks)]
    existing = _existing_ids(vector_store, ids)

    texts: list[str] = []
    metadatas: list[dict] = []
    new_ids: list[str] = []
    # Chunk IDs are supposed to be unique per document/page/chunk, but a
    # caller passing the same chunk twice (or two chunks built from the
    # same page with the same index) used to hand Chroma duplicate IDs
    # in one add_texts call, which fails or silently overwrites. Drop
    # in-batch repeats; the existing-IDs check above only covers what
    # is already stored, not repeats inside this batch.
    seen: set[str] = set()
    for chunk, chunk_id in zip(chunks, ids, strict=True):
        if chunk_id in existing or chunk_id in seen:
            continue
        text = _chunk_text(chunk)
        # Whitespace-only text is empty for retrieval purposes (the
        # prompt builder already skips it), but it used to be embedded
        # and stored here, wasting an embedding call on a chunk that
        # can never contribute to an answer.
        if not text.strip():
            continue
        seen.add(chunk_id)
        metadata = _chunk_metadata(chunk)
        # Assign, not setdefault: a metadata copy that is a list/int or
        # simply disagrees with the resolved id would otherwise reach
        # Chroma (which rejects non-scalar metadata) or come back from
        # retrieval naming a different chunk than the one stored.
        metadata["chunk_id"] = chunk_id
        texts.append(text)
        metadatas.append(metadata)
        new_ids.append(chunk_id)

    if new_ids:
        logger.info("Embedding started: collection=%s chunks=%s", collection_name, len(new_ids))
        try:
            _add_texts_in_batches(vector_store, texts, metadatas, new_ids, get_settings().embedding_batch_size)
            if hasattr(vector_store, "persist"):
                vector_store.persist()
        except Exception:
            logger.exception("Embedding/vector-store write failed")
            raise
        logger.info("Embedding completed: collection=%s chunks=%s", collection_name, len(new_ids))

    return new_ids


def index_documents(vector_store, documents: list, collection_name: str) -> None:
    """Compatibility wrapper for the existing Streamlit app path."""
    documents = list(documents or [])
    if not documents:
        raise ValueError("No chunks were generated from this PDF.")

    # Same normalisation as add_chunks_to_vector_store: this path
    # never opens the collection itself, so without it a padded or
    # blank name minted fallback IDs (" pdf_docs _0", "_0") instead
    # of failing like the main indexing path.
    collection_name = _normalised_collection_name(collection_name)
    ids = [_chunk_id(doc, f"{collection_name}_{index}") for index, doc in enumerate(documents)]
    existing = _existing_ids(vector_store, ids)
    # Build the three lists in one pass, like add_chunks_to_vector_store:
    # empty-text chunks are skipped instead of reaching the embedding
    # backend, and the lists cannot drift out of alignment.
    texts: list[str] = []
    metadatas: list[dict] = []
    new_ids: list[str] = []
    # Same in-batch duplicate-ID guard as add_chunks_to_vector_store:
    # without it, two documents sharing a chunk ID fail or overwrite
    # each other inside a single add_texts call.
    seen: set[str] = set()
    for doc, doc_id in zip(documents, ids, strict=True):
        if doc_id in existing or doc_id in seen:
            continue
        text = _chunk_text(doc)
        if not text.strip():  # whitespace-only: see add_chunks_to_vector_store
            continue
        seen.add(doc_id)
        # The main add_chunks_to_vector_store path stores chunk_id in the
        # metadata it writes; this compat path did not, so chunks indexed
        # here came back from retrieval without a chunk_id in metadata.
        metadata = _chunk_metadata(doc)
        # Assign for the same reason as add_chunks_to_vector_store: the
        # metadata copy must be the resolved string id actually stored.
        metadata["chunk_id"] = doc_id
        texts.append(text)
        metadatas.append(metadata)
        new_ids.append(doc_id)

    if new_ids:
        logger.info("Embedding started: collection=%s chunks=%s", collection_name, len(new_ids))
        try:
            _add_texts_in_batches(vector_store, texts, metadatas, new_ids, get_settings().embedding_batch_size)
            if hasattr(vector_store, "persist"):
                vector_store.persist()
        except Exception:
            logger.exception("Embedding/vector-store write failed")
            raise
        logger.info("Embedding completed: collection=%s chunks=%s", collection_name, len(new_ids))

