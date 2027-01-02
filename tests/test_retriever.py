
import pytest

from src import retriever


class FakeDoc:
    def __init__(self, text, metadata):
        self.page_content = text
        self.metadata = metadata


class FakeStore:
    def __init__(self):
        self.calls = []

    def similarity_search_with_relevance_scores(self, question, k, filter):
        self.calls.append((question, k, filter))
        return [(FakeDoc("chunk text", {"page_number": 2}), 0.9)]


def install_fake_store(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(retriever, "get_vector_store", lambda name: store)
    return store


def test_retrieve_relevant_chunks_passes_filter_and_score(monkeypatch):
    store = install_fake_store(monkeypatch)

    results = retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc")

    assert results[0]["text"] == "chunk text"
    assert results[0]["page_number"] == 2
    assert results[0]["similarity_score"] == 0.9
    assert store.calls[0][2] == {"document_id": "doc-abc"}


def test_retrieve_relevant_chunks_rejects_blank_question(monkeypatch):
    install_fake_store(monkeypatch)

    with pytest.raises(ValueError, match="question"):
        retriever.retrieve_relevant_chunks("   ", "pdf_docs", "doc-abc")


def test_retrieve_relevant_chunks_rejects_non_string_question(monkeypatch):
    install_fake_store(monkeypatch)

    # A non-string question is truthy, so it used to pass the blank
    # check and crash on .strip() with a bare AttributeError.
    with pytest.raises(ValueError, match="question"):
        retriever.retrieve_relevant_chunks(123, "pdf_docs", "doc-abc")


def test_retrieve_relevant_chunks_rejects_non_positive_top_k(monkeypatch):
    store = install_fake_store(monkeypatch)

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc", top_k=0)

    assert store.calls == []


def test_retrieve_relevant_chunks_rejects_non_integer_top_k(monkeypatch):
    store = install_fake_store(monkeypatch)

    # A string top_k used to raise a bare TypeError from the comparison,
    # and a float passed straight through to Chroma, which expects an
    # int count; both fail here now, before any backend call.
    for bad in ("5", 5.5, True, None):
        with pytest.raises(ValueError, match="top_k"):
            retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc", top_k=bad)

    assert store.calls == []


class _SearchStore:
    """Fake store recording the filter passed to similarity_search."""

    def __init__(self):
        self.calls = []

    def similarity_search(self, question, k, filter=None):
        self.calls.append((question, k, filter))
        return [FakeDoc("chunk text", {"page_number": 2})]


def test_retrieve_documents_passes_document_filter(monkeypatch):
    store = _SearchStore()

    docs = retriever.retrieve_documents(store, "What is this?", document_id="doc-abc")

    assert docs[0].page_content == "chunk text"
    assert store.calls[0][2] == {"document_id": "doc-abc"}


def test_retrieve_documents_rejects_none_vector_store():
    # A None store used to fail deep in similarity_search with a bare
    # AttributeError ("'NoneType' object has no attribute
    # 'similarity_search'").
    with pytest.raises(ValueError, match="vector_store must not be None"):
        retriever.retrieve_documents(None, "What is this?")


def test_retrieve_documents_rejects_non_string_question():
    store = _SearchStore()

    # A non-string question is truthy, so it used to pass the blank
    # check and crash on .strip() with a bare AttributeError.
    with pytest.raises(ValueError, match="question"):
        retriever.retrieve_documents(store, 123)

    assert store.calls == []


def test_retrieve_documents_rejects_non_integer_k():
    store = _SearchStore()

    # Same non-integer hole as top_k above: a string k raised a bare
    # TypeError from the comparison, and a float passed through to the
    # vector store, which expects an int count.
    for bad in ("3", 2.5, True, 0):
        with pytest.raises(ValueError, match="k must be a positive integer"):
            retriever.retrieve_documents(store, "What is this?", k=bad)

    assert store.calls == []


def test_retrieve_relevant_chunks_rejects_blank_document_id(monkeypatch):
    store = install_fake_store(monkeypatch)

    # A blank id used to filter on an empty id, match nothing and
    # return [] with no error — the generic "not found" answer instead
    # of a clear failure.
    with pytest.raises(ValueError, match="document_id"):
        retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "   ")

    assert store.calls == []


def test_retrieve_relevant_chunks_rejects_none_document_id(monkeypatch):
    store = install_fake_store(monkeypatch)

    # None used to reach Chroma as filter={"document_id": None} and
    # fail deep in the backend with a confusing where-clause error.
    with pytest.raises(ValueError, match="document_id must not be None"):
        retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", None)

    assert store.calls == []


def test_retrieve_documents_without_document_id_searches_whole_store(monkeypatch):
    store = _SearchStore()

    retriever.retrieve_documents(store, "What is this?")

    assert store.calls[0][2] is None


def test_retrieve_documents_rejects_blank_document_id(monkeypatch):
    store = _SearchStore()

    # A blank id is falsy, so the filter below became None and the
    # helper silently searched the whole collection — chunks from
    # other PDFs leaking into the answer. Only an omitted (None) id
    # means "search everything".
    with pytest.raises(ValueError, match="document_id"):
        retriever.retrieve_documents(store, "What is this?", document_id="  ")

    assert store.calls == []


def test_retrieve_relevant_chunks_tolerates_non_dict_metadata(monkeypatch):
    # A retrieved chunk can carry a non-dict metadata value (a stray
    # string from a JSON retriever, for example); dict() on it used to
    # raise ValueError/TypeError and lose the whole retrieval instead
    # of returning the chunk with empty metadata.
    class StringMetadataStore:
        def similarity_search_with_relevance_scores(self, question, k, filter):
            return [
                (FakeDoc("chunk text", "page 3"), 0.9),
                (FakeDoc("other text", 123), 0.8),
            ]

    monkeypatch.setattr(retriever, "get_vector_store", lambda name: StringMetadataStore())

    results = retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc")

    assert results[0]["text"] == "chunk text"
    assert results[0]["metadata"] == {}
    assert results[0]["page_number"] is None
    assert results[1]["metadata"] == {}


def test_retrieve_relevant_chunks_keeps_plain_dict_chunks(monkeypatch):
    # Plain-dict chunks (from a JSON retriever) carry their text under
    # "page_content"/"text" keys and their metadata under "metadata":
    # getattr on a dict used to return "" for the text and {} for the
    # metadata, so the chunk reached the LLM as an empty block with no
    # page — the same tolerance the prompt builder already applies.
    class DictStore:
        def similarity_search_with_relevance_scores(self, question, k, filter):
            return [
                ({"page_content": "dict text", "metadata": {"page_number": 2}}, 0.9),
                ({"text": "text-key chunk", "metadata": {"page": 5}}, 0.8),
                ({"page_content": "no metadata chunk"}, 0.7),
            ]

    monkeypatch.setattr(retriever, "get_vector_store", lambda name: DictStore())

    results = retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc")

    assert results[0]["text"] == "dict text"
    assert results[0]["page_number"] == 2
    assert results[0]["metadata"] == {"page_number": 2}
    assert results[1]["text"] == "text-key chunk"
    assert results[1]["page_number"] == 5
    assert results[2]["text"] == "no metadata chunk"
    assert results[2]["page_number"] is None
    assert results[2]["metadata"] == {}


def test_retrieve_relevant_chunks_unset_page_content_does_not_shadow_real_text(
    monkeypatch,
):
    # A JSON chunk serialising both keys with page_content unset
    # (None/blank/a stray number) beside a real text used to reach
    # the LLM as an empty block, because dict.get only falls back
    # when the key is absent.
    class ShadowedStore:
        def similarity_search_with_relevance_scores(self, question, k, filter):
            return [
                (
                    {
                        "page_content": None,
                        "text": "real text",
                        "metadata": {"page_number": 2},
                    },
                    0.9,
                ),
                ({"page_content": "  ", "text": "blank-shadowed"}, 0.8),
                ({"page_content": 123, "text": "number-shadowed"}, 0.7),
                ({"page_content": "primary", "text": "secondary"}, 0.6),
            ]

    monkeypatch.setattr(retriever, "get_vector_store", lambda name: ShadowedStore())

    results = retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc")

    assert [result["text"] for result in results] == [
        "real text",
        "blank-shadowed",
        "number-shadowed",
        "primary",
    ]


def test_retrieve_relevant_chunks_unset_page_number_does_not_shadow_real_page(
    monkeypatch,
):
    # Metadata carrying both keys with page_number unset (None/blank/
    # a bool) beside a real page used to report that unset value as
    # the chunk's page, because dict.get only falls back when the
    # key is absent — even though rag_chain recovers the real page
    # from the same metadata. A valid page_number still wins.
    class ShadowedPageStore:
        def similarity_search_with_relevance_scores(self, question, k, filter):
            return [
                ({"page_content": "a", "metadata": {"page_number": None, "page": 5}}, 0.9),
                ({"page_content": "b", "metadata": {"page_number": "  ", "page": 7}}, 0.8),
                ({"page_content": "c", "metadata": {"page_number": True, "page": 9}}, 0.7),
                ({"page_content": "d", "metadata": {"page_number": 3, "page": 9}}, 0.6),
                ({"page_content": "e", "metadata": {"page_number": "abc"}}, 0.5),
            ]

    monkeypatch.setattr(
        retriever, "get_vector_store", lambda name: ShadowedPageStore()
    )

    results = retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", "doc-abc")

    assert [result["page_number"] for result in results] == [5, 7, 9, 3, None]


def test_retrieve_relevant_chunks_rejects_blank_collection_name(monkeypatch):
    store = install_fake_store(monkeypatch)

    # A blank name used to reach Chroma, which rejects it deep in the
    # backend with a confusing error; fail here like the blank
    # document_id check, before any backend call.
    for bad_name in ("", "   "):
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            retriever.retrieve_relevant_chunks("What is this?", bad_name, "doc-abc")

    assert store.calls == []


def test_retrieval_normalises_document_id_like_the_index(monkeypatch):
    # The chunker stores a scalar document_id as a stripped string
    # (123 -> "123"), so filtering on the raw int or a padded string
    # matched nothing and returned the generic "not found" answer.
    store = install_fake_store(monkeypatch)
    retriever.retrieve_relevant_chunks("What is this?", " pdf_docs ", 123)
    assert store.calls[0][2] == {"document_id": "123"}

    search_store = _SearchStore()
    retriever.retrieve_documents(search_store, "What is this?", document_id=" doc-abc ")
    assert search_store.calls[0][2] == {"document_id": "doc-abc"}

    # A bool/list is not an id at all; str() of it used to pass the
    # blank check and filter on garbage.
    for bad in (True, ["doc-abc"], {"id": "doc-abc"}):
        with pytest.raises(ValueError, match="document_id"):
            retriever.retrieve_documents(search_store, "What is this?", document_id=bad)


def test_retrieval_rejects_non_finite_float_ids(monkeypatch):
    # inf/nan stringified to "inf"/"nan" and filtered on that, matching
    # nothing (the chunker never indexes under it) instead of naming
    # the bad id before any backend call.
    store = install_fake_store(monkeypatch)
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="document_id"):
            retriever.retrieve_relevant_chunks("What is this?", "pdf_docs", bad)
        with pytest.raises(ValueError, match="collection_name"):
            retriever.retrieve_relevant_chunks("What is this?", bad, "doc-abc")
    assert store.calls == []
