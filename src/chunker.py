import math
from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.text_cleaner import clean_text


@dataclass(frozen=True)     
class TextChunk: 
    """A small piece of page text ready for embedding and retrieval."""   
  
    chunk_id: str   
    document_id: str   
    file_name: str  
    page_number: int  
    chunk_index: int 
    text: str 
    metadata: dict[str, Any] 
 
 
def _page_value(page: Any, name: str, default: Any = None) -> Any:
    """Read values from a dataclass/object page or from its metadata dict."""
    if isinstance(page, dict):
        value = page.get(name, default)
        metadata = page.get("metadata") or {}
    else:
        value = getattr(page, name, default)
        metadata = getattr(page, "metadata", None) or {}
    # A metadata value that is not a dict (a stray string from a JSON
    # retriever, for example) used to crash here on .get with a bare
    # AttributeError and lose the whole document; treat it as no
    # metadata instead so the top-level value is used.
    if not isinstance(metadata, dict):
        metadata = {}
    metadata_value = metadata.get(name, value)
    # A metadata key present with a None/blank value (a JSON retriever
    # serialising an unset field) used to shadow the real top-level
    # value: metadata {"text": None} dropped the whole page as empty,
    # and {"document_id": None} indexed it under "unknown_document"
    # so the retriever's document_id filter never matched. None/blank
    # means "unset" everywhere else in the pipeline, so fall back to
    # the top-level value (or the caller's default) instead.
    if metadata_value is None or (
        isinstance(metadata_value, str) and not metadata_value.strip()
    ):
        return value
    # The same shadowing with a non-blank unusable value: metadata
    # {"text": 123} dropped the page as empty, {"page_number": True}
    # reported page 0, and {"document_id": inf} indexed under
    # "unknown_document" — each beside a real top-level value the
    # metadata copy was merely duplicating. A value the field's own
    # parser would reject/fall back on is "unset" here too, so the
    # top-level value wins; a usable metadata value still does.
    if _metadata_value_unusable(name, metadata_value):
        return value
    return metadata_value


def _metadata_value_unusable(name: str, value: Any) -> bool:
    """True when a metadata copy cannot serve as the named field."""
    if isinstance(value, bool):
        return True
    if name == "text":
        return not isinstance(value, str)
    if name in ("document_id", "file_name"):
        return not isinstance(value, (str, int, float)) or (
            isinstance(value, float) and not math.isfinite(value)
        )
    if name == "page_number":
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return True
        return not math.isfinite(number) or number < 0
    return False


def _page_number(page: Any) -> int:
    """Return a page's page number, tolerating string/float/missing values.

    PDF loaders normally emit ints, but a metadata value such as "3",
    3.0, or a stray non-numeric string used to crash chunking with a
    bare ValueError/TypeError and lose the whole document. Fall back to
    page 0 instead so one odd page number cannot drop the rest.
    """
    raw = _page_value(page, "page_number", 0)
    if isinstance(raw, bool):
        # A boolean is not a page: float(True) is 1.0, so without this
        # a True page number silently became page 1. rag_chain's
        # _source_page already rejects bools the same way; chunking
        # should fall back to page 0 like any other unparseable value.
        return 0
    try:
        number = int(float(raw))
    except (TypeError, ValueError, OverflowError):
        # int(float("inf")) raises OverflowError, not ValueError: a
        # non-finite page number must fall back to page 0 like any
        # other unparseable value, not crash chunking.
        return 0
    # A negative page number is not a page either: downstream citation
    # helpers all reject negatives, so the chunk would be indexed but
    # never citable and its page silently lost. Fall back to page 0
    # like any other unparseable value.
    return number if number >= 0 else 0


def _page_label(page: Any, name: str, default: str) -> str:
    """Return a page's document_id/file_name as a non-blank string.

    The defaults only applied when the key was absent: an explicit
    None (or a list from a JSON retriever) flowed into the chunk ID
    ("None_page_1_chunk_0") and into Chroma metadata, which rejects
    None/list values deep in the backend. An int id indexed as an int
    also never matched the retriever's string document_id filter.
    Coerce scalar values to str and fall back to the default for
    anything else, like _page_number falls back to page 0.
    """
    raw = _page_value(page, name, default)
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return default
    # A non-finite float label stringified to "inf"/"nan": the chunk was
    # indexed under document_id "inf" (never matching the retriever's
    # filter for the real document) with file_name "nan" cited to the
    # user. It is not a label, so fall back like the other bad values.
    if isinstance(raw, float) and not math.isfinite(raw):
        return default
    label = str(raw).strip()
    return label or default


def chunk_pages(
    pages: list,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Split extracted PDF pages into stable, metadata-rich text chunks.

    The defaults match the app's configured defaults (CHUNK_SIZE=900,
    CHUNK_OVERLAP=180 in config.py/.env.example): the size was aligned
    earlier but the overlap was left at 150, so the same PDF chunked
    differently depending on whether the caller passed the config values
    explicitly or relied on these defaults.
    """
    # A bool is not a size (True silently chunked one character at a
    # time), a float passed the comparisons and then crashed deep in
    # the splitter, and a string raised a bare TypeError from the
    # comparison itself; reject non-integers up front like the
    # retriever rejects a non-integer top_k.
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise ValueError(f"chunk_overlap must be a non-negative integer, got {chunk_overlap!r}.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    # A None pages list used to raise a bare TypeError ("'NoneType'
    # object is not iterable") from the loop below; fail fast with a
    # clear error like the chunk_size/overlap checks above.
    if pages is None:
        raise ValueError("pages must not be None.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[TextChunk] = []
    seen_chunk_ids: set[str] = set()
    for page in pages:
        text = clean_text(_page_value(page, "text", ""))
        if not text:
            continue

        document_id = _page_label(page, "document_id", "unknown_document")
        file_name = _page_label(page, "file_name", "unknown.pdf")
        page_number = _page_number(page)

        # Chunk indexes restart per page, which keeps chunk IDs readable and stable.
        for chunk_index, raw_chunk in enumerate(splitter.split_text(text)):
            chunk_text = clean_text(raw_chunk)
            if not chunk_text:
                continue

            chunk_id = f"{document_id}_page_{page_number}_chunk_{chunk_index}"
            # Page numbers can repeat within one document (numbering
            # restarts per section, or pages from a merged PDF), and
            # chunk indexes restart per page — so two different chunks
            # could mint the same ID, and the vector store's in-batch
            # dedupe then silently dropped the second chunk's text
            # from the index. Keep the first ID stable and suffix
            # repeats so every chunk stays indexable.
            if chunk_id in seen_chunk_ids:
                suffix = 2
                while f"{chunk_id}_{suffix}" in seen_chunk_ids:
                    suffix += 1
                chunk_id = f"{chunk_id}_{suffix}"
            seen_chunk_ids.add(chunk_id)
            metadata = {
                "document_id": document_id,
                "file_name": file_name,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            }
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    file_name=file_name,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    metadata=metadata, 
                )  
            )
   
    if not chunks:
        raise ValueError("No text chunks were created. Check that the PDF text is not empty.")

    return chunks

 
def chunk_pdf_pages(pages: list, chunk_size: int = 900, chunk_overlap: int = 180):
    """Compatibility wrapper for the existing Streamlit/vector-store code."""
    from langchain_core.documents import Document
 
    return [
        Document(
            page_content=chunk.text,
            metadata={**chunk.metadata, "page": chunk.page_number, "chunk": chunk.chunk_index},
        )
        for chunk in chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    ]
