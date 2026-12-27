from dataclasses import dataclass
from typing import Any

FALLBACK_ANSWER = "I could not find this information in the uploaded PDF."

SYSTEM_PROMPT = f"""
You answer questions using only the supplied PDF context.
Do not use outside knowledge.
Use all relevant context, ignore unrelated chunks, and combine facts when the context supports it.
If the answer is not clearly present in the context, reply exactly:
{FALLBACK_ANSWER}
Give a direct answer first, then cite useful page numbers in parentheses.
""".strip()


@dataclass(frozen=True)
class Message:
    """Small message object compatible with our local LLM wrapper and tests."""

    content: str


def _metadata(doc: Any) -> dict:
    """Return a document's metadata dict, tolerating a None metadata value.

    Some retrievers hand back chunks with metadata=None; without this guard
    a single such chunk crashed prompt building with AttributeError.
    Plain-dict chunks (from a JSON retriever) carry their metadata under
    the "metadata" key instead of an attribute; without this branch the
    chunk's text and page were silently dropped from the prompt.
    """
    if isinstance(doc, dict):
        raw = doc.get("metadata")
    else:
        raw = getattr(doc, "metadata", None)
    return raw if isinstance(raw, dict) else {}


def _chunk_text(doc: Any) -> str:
    """Return a chunk's text, or "" when it carries no usable text.

    Plain-dict chunks (from a JSON retriever) carry their text under
    "page_content"/"text" keys, not attributes: getattr on a dict
    returned "" for both, so the chunk was skipped as empty and never
    reached the LLM at all. A non-string text (an int page number
    passed as text, for example) is truthy, so it passed the old
    empty check and was rendered into the prompt as a bare "123"
    block — and billed an LLM call when it was the only chunk. The
    chunker (clean_text) and vector store (_chunk_text) already
    treat non-string text as no text; do the same here so the prompt
    and source_pages only cover real text.

    An unset page_content must not shadow a real text either: a JSON
    retriever serialising both keys with page_content=None (or blank,
    or a stray number) beside text="..." used to drop the chunk from
    the prompt entirely, because dict.get/getattr only fall back when
    the key/attribute is absent — the same shadowing _doc_page already
    guards for page/page_number. Try each key until one carries
    non-blank text; a real page_content still wins when both are set.
    """
    if isinstance(doc, dict):
        candidates = (doc.get("page_content"), doc.get("text"))
    else:
        candidates = (getattr(doc, "page_content", None), getattr(doc, "text", None))
    for text in candidates:
        if isinstance(text, str) and text.strip():
            return text
    return ""


def build_context(documents: list[Any]) -> str:
    """Format retrieved chunks with their page numbers for the LLM."""
    # A None list used to crash the loop below with a bare TypeError;
    # fail fast with a clear error like chunk_pages does for a None
    # pages list. (answer_question still returns the fallback for an
    # empty/missing list; this guard is for direct callers.)
    if documents is None:
        raise ValueError("documents must not be None.")
    blocks = []
    for doc in documents:
        text = _chunk_text(doc)
        # An empty-text chunk used to contribute a bare "[Page 3]" block
        # with nothing after it, which reads to the LLM as a cited source
        # with no content; skip it so citations only cover real text.
        # Whitespace-only text is the same bare block with spaces in it,
        # so it is skipped too.
        if not text.strip():
            continue
        # Render the page the same way source_pages reports it: an
        # integral float (3.0) cites as "[Page 3]", and a value that is
        # not a page at all cites as "[Page unknown]" instead of
        # "[Page 3.0]" or "[Page abc]".
        page = _doc_page(doc)
        blocks.append(
            f"[Page {page if page is not None else 'unknown'}]\n"
            f"{text}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, documents: list[Any]) -> str:
    """Create the exact RAG prompt sent to the LLM."""
    # answer_question already rejects a blank question, but a direct
    # caller could still send "Question: None" (or an empty question)
    # to the LLM and bill a call that cannot be answered; fail fast
    # here too, with the same message. A non-string question is
    # truthy, so it passed the blank check and crashed on .strip()
    # with a bare AttributeError instead.
    if not isinstance(question, str) or not question.strip():
        raise ValueError("The question must not be empty.")
    return f"{SYSTEM_PROMPT}\n\nPDF context:\n{build_context(documents)}\n\nQuestion: {question}"


def _response_text(response) -> str:
    # Some LLM wrappers return content=None (empty response) or a
    # non-string payload; getattr's default only covers a missing
    # attribute, so None used to crash here with AttributeError on
    # .strip() and lose the whole answer instead of falling back.
    content = getattr(response, "content", None)
    if content is None:
        return ""
    if not isinstance(content, str):
        content = str(content)
    return content.strip()


def _source_page(page: Any) -> int | None:
    """Parse a cited page number, or None when it is not a page.

    Chunks can carry page numbers as ints, digit strings, or integral
    floats (3.0 from a JSON retriever); the old str.isdigit() check
    dropped 3.0 entirely, so a cited chunk vanished from source_pages
    even though build_context cited it as [Page 3.0]. Non-integral
    floats (3.5) and negative values are still not pages.
    """
    if isinstance(page, bool):
        return None
    try:
        value = float(page)
    except (TypeError, ValueError, OverflowError):
        # float(10**400) raises OverflowError, not ValueError: a huge
        # int page from a JSON retriever is not a page either, and
        # must not crash citation rendering (chunker._page_number
        # already guards this).
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    number = int(value)
    if number != value or number < 0:
        return None
    return number


def _doc_page(doc: Any) -> int | None:
    """Return a chunk's cited page from its page/page_number metadata.

    The two keys are written by different paths (chunk_pdf_pages adds
    "page", the chunker stores "page_number"), and a JSON retriever
    can carry both with one unset: metadata {"page": None,
    "page_number": 3} used to shadow the real page because
    dict.get("page", ...) only falls back when the key is absent, so
    the chunk cited as "[Page unknown]" and vanished from
    source_pages. Try each key until one parses as a page; a valid
    "page" still wins when both are present.
    """
    metadata = _metadata(doc)
    page = _source_page(metadata.get("page"))
    if page is None:
        page = _source_page(metadata.get("page_number"))
    return page


def format_final_answer(answer: str, documents: list[Any]) -> dict:
    # A non-string answer (None from a wrapper, or a raw value passed
    # by a direct caller) used to crash on .strip() with a bare
    # AttributeError and lose the whole turn; coerce it like
    # _response_text does, so only a genuinely empty answer falls back.
    if answer is None:
        text = ""
    elif isinstance(answer, str):
        text = answer.strip()
    else:
        text = str(answer).strip()
    # Same None-list guard as build_context above: a None documents
    # list used to crash the comprehension below with a bare TypeError.
    if documents is None:
        raise ValueError("documents must not be None.")
    pages = sorted(
        {
            page_number
            for doc in documents
            for page_number in [_doc_page(doc)]
            # Only chunks that contributed text to the prompt are
            # sources: an empty/non-string-text chunk was skipped by
            # build_context, so citing its page would name a source
            # the LLM never saw.
            if page_number is not None and _chunk_text(doc).strip()
        }
    )
    # A fallback answer ("could not find", or an empty reply coerced
    # to it) must not carry source pages: the UI renders them as
    # "Page N" pills under an answer saying the information is not
    # there. Evaluation still sees retrieval pages via its own
    # fallback when source_pages is empty.
    if not text or text == FALLBACK_ANSWER:
        return {"answer": FALLBACK_ANSWER, "source_pages": []}
    return {"answer": text, "source_pages": pages}


def answer_question(question: str, documents: list[Any], llm) -> dict:
    """Ask the LLM to answer only from retrieved PDF chunks."""
    # A non-string question (e.g. 123) is truthy, so it passed the
    # blank check and crashed on .strip() with a bare AttributeError.
    if not isinstance(question, str) or not question.strip():
        raise ValueError("The question must not be empty.")
    # A missing LLM used to fail deep in the call as a bare
    # AttributeError ("'NoneType' object has no attribute 'invoke'") —
    # the same caller mistake as a blank question, so fail the same way.
    if llm is None:
        raise ValueError("llm must not be None.")
    # Materialise once: a generator of chunks was exhausted building
    # the prompt, so format_final_answer then saw an empty list and
    # the answer came back with no source_pages even though the
    # prompt cited them.
    documents = list(documents or [])
    if not documents:
        return {"answer": FALLBACK_ANSWER, "source_pages": []}
    # Documents whose text is all empty/whitespace leave no context to
    # answer from; without this the LLM was still billed for a prompt
    # with a bare "[Page 3]" block (or no context at all) instead of
    # returning the same fallback an empty document list gets.
    if not build_context(documents):
        return {"answer": FALLBACK_ANSWER, "source_pages": []}

    response = llm.invoke([Message(content=build_prompt(question, documents))])
    return format_final_answer(_response_text(response), documents)

