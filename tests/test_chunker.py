import sys
import types

import pytest

from src.pdf_loader import PageDocument


class FakeRecursiveCharacterTextSplitter:
    def __init__(self, chunk_size, chunk_overlap, separators=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text):
        step = self.chunk_size - self.chunk_overlap
        return [text[index : index + self.chunk_size] for index in range(0, len(text), step)]


def install_fake_splitter(monkeypatch):
    module = types.ModuleType("langchain_text_splitters")
    module.RecursiveCharacterTextSplitter = FakeRecursiveCharacterTextSplitter
    monkeypatch.setitem(sys.modules, "langchain_text_splitters", module)


def page(text, page_number=2):
    return PageDocument(
        document_id="doc-abc",
        file_name="guide.pdf",
        page_number=page_number,
        text=text,
        metadata={"source": "test"},
    )


def test_chunk_pdf_pages_defaults_match_chunk_pages(monkeypatch):
    install_fake_splitter(monkeypatch)
    # langchain_core is not installed in this env; stub the Document
    # the compatibility wrapper imports.
    from dataclasses import dataclass

    @dataclass
    class FakeDocument:
        page_content: str
        metadata: dict

    core = types.ModuleType("langchain_core")
    documents = types.ModuleType("langchain_core.documents")
    documents.Document = FakeDocument
    core.documents = documents
    monkeypatch.setitem(sys.modules, "langchain_core", core)
    monkeypatch.setitem(sys.modules, "langchain_core.documents", documents)
    from src.chunker import chunk_pages, chunk_pdf_pages

    # chunk_pdf_pages used to default to 1000 while chunk_pages and the
    # config default to 900, so the same PDF chunked differently
    # depending on which entry point a caller used.
    pages = [page("x" * 2500)]
    wrapped = [doc.page_content for doc in chunk_pdf_pages(pages)]
    direct = [chunk.text for chunk in chunk_pages(pages)]
    assert wrapped == direct


def test_chunker_defaults_match_app_config(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages
    from src.config import get_settings

    # The chunker defaults must stay in step with the configured
    # defaults: a caller relying on them should get the same chunks as
    # the app, which passes the config values explicitly.
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)
    settings = get_settings()

    chunk = chunk_pages([page("x" * 2500)])[0]

    assert chunk.metadata["chunk_size"] == settings.chunk_size == 900
    assert chunk.metadata["chunk_overlap"] == settings.chunk_overlap == 180


def test_chunk_pages_creates_chunks(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    chunks = chunk_pages([page("abcdefghijklmnopqrstuvwxyz")], chunk_size=10, chunk_overlap=2)

    assert len(chunks) == 4
    assert chunks[0].text == "abcdefghij"
    assert chunks[0].chunk_id == "doc-abc_page_2_chunk_0"


def test_chunk_pages_skips_empty_text(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    chunks = chunk_pages(
        [page("   "), page("real text", page_number=3)],
        chunk_size=20,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 3
    assert chunks[0].text == "real text"


def test_chunk_pages_rejects_overlap_greater_than_or_equal_to_size(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_pages([page("text")], chunk_size=100, chunk_overlap=100)


def test_chunk_pages_rejects_negative_overlap(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # Only overlap >= size was checked, so a negative overlap slipped
    # through to the splitter instead of failing with a clear error.
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_pages([page("text")], chunk_size=100, chunk_overlap=-5)


def test_chunk_pages_raises_when_no_chunks_created(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    with pytest.raises(ValueError, match="No text chunks"):
        chunk_pages([page("   ")], chunk_size=100, chunk_overlap=10)


def test_chunk_pages_tolerates_non_int_page_numbers(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # A string page number parses, a float truncates, and a non-numeric
    # value falls back to page 0 instead of dropping the whole document.
    chunks = chunk_pages(
        [
            page("first page", page_number="3"),
            page("second page", page_number=4.7),
            page("third page", page_number="not-a-page"),
        ],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert [chunk.page_number for chunk in chunks] == [3, 4, 0]


def test_chunk_pages_treats_negative_page_number_as_unknown(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # Downstream citation helpers all reject negative pages, so a
    # chunk stored with page -2 was indexed but never citable and its
    # page was silently lost; fall back to page 0 like other
    # unparseable values.
    chunks = chunk_pages(
        [page("first page", page_number=-2)],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert [chunk.page_number for chunk in chunks] == [0]


def test_chunk_pages_treats_boolean_page_number_as_unknown(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # float(True) is 1.0, so a boolean page number used to silently
    # become page 1 instead of falling back to page 0 like other
    # unparseable values (rag_chain._source_page already rejects bools).
    chunks = chunk_pages(
        [
            page("first page", page_number=True),
            page("second page", page_number=False),
        ],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert [chunk.page_number for chunk in chunks] == [0, 0]


def test_chunk_pages_tolerates_non_finite_page_numbers(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # int(float("inf")) raises OverflowError, not ValueError, so a
    # non-finite page number used to crash chunking instead of
    # falling back to page 0 like other unparseable values.
    chunks = chunk_pages(
        [
            page("first page", page_number=float("inf")),
            page("second page", page_number=float("nan")),
        ],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert [chunk.page_number for chunk in chunks] == [0, 0]


def test_chunk_pages_tolerates_non_dict_metadata(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # A dict page whose metadata is a stray string (not a dict) used to
    # crash chunking on .get with AttributeError; the top-level values
    # are used instead and the page still chunks.
    chunks = chunk_pages(
        [
            {
                "text": "hello world",
                "document_id": "doc-abc",
                "file_name": "guide.pdf",
                "page_number": 2,
                "metadata": "not-a-dict",
            }
        ],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 2
    assert chunks[0].text == "hello world"


def test_chunk_pages_skips_non_string_text(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # A page whose text is not a string (an int from a JSON retriever)
    # used to crash clean_text on .replace; it is skipped instead and
    # the other pages still chunk.
    chunks = chunk_pages(
        [
            {"text": 123, "document_id": "d", "file_name": "f.pdf", "page_number": 1},
            page("real text", page_number=3),
        ],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 3


def test_chunk_pages_adds_required_metadata(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    chunk = chunk_pages([page("hello world")], chunk_size=50, chunk_overlap=5)[0]

    assert chunk.metadata == {
        "document_id": "doc-abc",
        "file_name": "guide.pdf",
        "page_number": 2,
        "chunk_index": 0,
        "chunk_id": "doc-abc_page_2_chunk_0",
        "chunk_size": 50,
        "chunk_overlap": 5,
    }


def test_chunk_pages_rejects_none_pages(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # A None pages list used to raise a bare TypeError ("'NoneType'
    # object is not iterable") from the loop instead of a clear error.
    with pytest.raises(ValueError, match="pages must not be None"):
        chunk_pages(None)


def test_chunk_pages_makes_ids_unique_when_page_numbers_repeat(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # Page numbering can restart per section (or repeat in a merged
    # PDF) while chunk indexes restart per page, so two different
    # chunks minted the same ID and the vector store's in-batch
    # dedupe silently dropped the second chunk from the index.
    chunks = chunk_pages(
        [page("alpha text", page_number=1), page("beta text", page_number=1)],
        chunk_size=50,
        chunk_overlap=0,
    )

    assert [chunk.chunk_id for chunk in chunks] == [
        "doc-abc_page_1_chunk_0",
        "doc-abc_page_1_chunk_0_2",
    ]
    assert [chunk.metadata["chunk_id"] for chunk in chunks] == [
        chunk.chunk_id for chunk in chunks
    ]
    assert [chunk.text for chunk in chunks] == ["alpha text", "beta text"]


def test_chunk_pages_rejects_non_integer_chunk_settings(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # True is int 1, so a bool chunk_size silently produced
    # one-character chunks; a float passed the range checks and
    # crashed inside the splitter, and a string raised a bare
    # TypeError from the comparison. All are caller errors and
    # should fail with the same clear ValueError as a bad range.
    for size, overlap in [(True, 0), (900.5, 10), ("900", 10), (900, True), (900, 10.5), (900, "10")]:
        with pytest.raises(ValueError, match="chunk_"):
            chunk_pages([page("hello world")], chunk_size=size, chunk_overlap=overlap)


def test_chunk_pages_normalises_document_id_and_file_name(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # An explicit None/list document_id or file_name (from a JSON
    # retriever) used to flow into the chunk ID and Chroma metadata,
    # which rejects None/list values; an int id never matched the
    # retriever's string filter. Scalars coerce to str, the rest
    # fall back to the existing defaults.
    chunks = chunk_pages(
        [{"text": "alpha text", "metadata": {"document_id": None, "file_name": ["x"]}}],
        chunk_size=50,
        chunk_overlap=0,
    )
    assert chunks[0].document_id == "unknown_document"
    assert chunks[0].file_name == "unknown.pdf"
    assert chunks[0].chunk_id == "unknown_document_page_0_chunk_0"
    assert chunks[0].metadata["document_id"] == "unknown_document"

    chunks = chunk_pages(
        [{"text": "beta text", "document_id": 123, "file_name": "  guide.pdf  "}],
        chunk_size=50,
        chunk_overlap=0,
    )
    assert chunks[0].document_id == "123"
    assert chunks[0].file_name == "guide.pdf"


def test_chunk_pages_metadata_none_or_blank_does_not_shadow_top_level(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # A metadata key present with a None/blank value (a JSON retriever
    # serialising an unset field) used to shadow the real top-level
    # value: {"text": None} dropped the whole page as empty, and
    # {"document_id": None} indexed it under "unknown_document" so the
    # retriever's document_id filter never matched it.
    chunks = chunk_pages(
        [
            {
                "text": "hello world",
                "document_id": "doc-abc",
                "file_name": "guide.pdf",
                "page_number": 2,
                "metadata": {
                    "text": None,
                    "document_id": None,
                    "file_name": "  ",
                    "page_number": None,
                },
            }
        ],
        chunk_size=50,
        chunk_overlap=5,
    )

    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].document_id == "doc-abc"
    assert chunks[0].file_name == "guide.pdf"
    assert chunks[0].page_number == 2

    # A real metadata value still wins over the top-level one.
    chunks = chunk_pages(
        [
            {
                "text": "hello world",
                "document_id": "top-level",
                "page_number": 2,
                "metadata": {"document_id": "from-metadata", "page_number": 7},
            }
        ],
        chunk_size=50,
        chunk_overlap=5,
    )
    assert chunks[0].document_id == "from-metadata"
    assert chunks[0].page_number == 7


def test_chunk_pages_non_finite_float_labels_fall_back(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # inf/nan document_id/file_name stringified to "inf"/"nan", indexing
    # the chunk under an id the retriever filter never matches.
    chunks = chunk_pages(
        [{"text": "hello world", "document_id": float("inf"), "file_name": float("nan")}],
        chunk_size=50,
        chunk_overlap=5,
    )
    assert chunks[0].document_id == "unknown_document"
    assert chunks[0].file_name == "unknown.pdf"
    assert chunks[0].chunk_id.startswith("unknown_document_page_")


def test_chunk_pages_unusable_metadata_does_not_shadow_top_level(monkeypatch):
    install_fake_splitter(monkeypatch)
    from src.chunker import chunk_pages

    # None/blank metadata already fell back, but a non-blank unusable
    # copy still shadowed the real top-level value: {"text": 123}
    # dropped the page, {"page_number": True} reported page 0, and
    # {"document_id": inf} indexed under "unknown_document".
    base = {
        "text": "hello world",
        "document_id": "real-doc",
        "file_name": "guide.pdf",
        "page_number": 5,
    }
    for metadata in (
        {"text": 123},
        {"page_number": True},
        {"page_number": "not-a-page"},
        {"document_id": float("inf")},
        {"file_name": ["guide.pdf"]},
    ):
        chunks = chunk_pages(
            [{**base, "metadata": metadata}], chunk_size=50, chunk_overlap=5
        )
        assert chunks[0].text == "hello world"
        assert chunks[0].document_id == "real-doc"
        assert chunks[0].file_name == "guide.pdf"
        assert chunks[0].page_number == 5
