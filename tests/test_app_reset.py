"""Regression tests for the Streamlit app's document-reset button.

app.py imports streamlit at module level, and streamlit (like the
langchain packages) is not installed in the test environment, so both
are stubbed here before importing app — the same approach the chunker
tests use for langchain_text_splitters.
"""

import sys
import types
from contextlib import contextmanager

import pytest


class _SessionState(dict):
    """A dict with attribute access, like Streamlit's session state."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(item) from None

    def __setattr__(self, item, value):
        self[item] = value


class _FakeStreamlit(types.ModuleType):
    """Only the Streamlit surface reset_current_document() touches."""

    def __init__(self):
        super().__init__("streamlit")
        self.session_state = _SessionState()
        self.calls = []

    def set_page_config(self, *args, **kwargs):
        self.calls.append(("set_page_config", args))

    def warning(self, *args, **kwargs):
        self.calls.append(("warning", args))

    def error(self, *args, **kwargs):
        self.calls.append(("error", args))

    def success(self, *args, **kwargs):
        self.calls.append(("success", args))

    @contextmanager
    def spinner(self, *args, **kwargs):
        yield

    @contextmanager
    def expander(self, *args, **kwargs):
        yield

    def markdown(self, *args, **kwargs):
        self.calls.append(("markdown", args))

    def write(self, *args, **kwargs):
        self.calls.append(("write", args))


def _install_stubs():
    if "streamlit" not in sys.modules:
        sys.modules["streamlit"] = _FakeStreamlit()
    if "langchain_text_splitters" not in sys.modules:
        module = types.ModuleType("langchain_text_splitters")

        class _FakeSplitter:
            # Same step-slicing behaviour as the fake splitter in
            # tests/test_chunker.py: src.chunker binds whichever
            # splitter class is installed when it is first imported,
            # so this stub must chunk the same way or the chunker
            # tests fail when this module runs first.
            def __init__(self, chunk_size, chunk_overlap, separators=None):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap

            def split_text(self, text):
                step = self.chunk_size - self.chunk_overlap
                return [
                    text[index : index + self.chunk_size]
                    for index in range(0, len(text), step)
                ]

        module.RecursiveCharacterTextSplitter = _FakeSplitter
        sys.modules["langchain_text_splitters"] = module


_install_stubs()

import app  # noqa: E402


@pytest.fixture
def indexed_state():
    state = app.st.session_state
    state.clear()
    app.st.calls.clear()
    state.update(
        {
            "document_id": "doc-123",
            "collection_name": "pdf_abc",
            "vector_store": object(),
            "page_count": 3,
            "chunk_count": 10,
            "file_name": "guide.pdf",
            "indexed_upload": "signature",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    return state


class _FakeStore:
    def __init__(self):
        self.deleted = []

    def delete(self, where=None, **kwargs):
        self.deleted.append(where)


def test_reset_deletes_only_this_document(monkeypatch, indexed_state):
    # Yesterday's public-delete refactor dropped the `store = ...`
    # assignment, so this always failed with a NameError that the
    # generic handler swallowed as "Vector database reset failed".
    store = _FakeStore()
    monkeypatch.setattr(app, "get_vector_store", lambda name: store)

    assert app.reset_current_document() is True

    assert store.deleted == [{"document_id": "doc-123"}]
    assert indexed_state["document_id"] is None
    assert indexed_state["collection_name"] is None
    assert indexed_state["vector_store"] is None
    assert indexed_state["page_count"] == 0
    assert indexed_state["chunk_count"] == 0
    assert indexed_state["file_name"] is None
    assert indexed_state["indexed_upload"] is None
    assert indexed_state["messages"] == []
    assert ("success",) in [(name,) for name, _ in app.st.calls]


def test_reset_without_document_warns_and_opens_no_store(monkeypatch):
    app.st.session_state.clear()
    app.st.calls.clear()
    app.st.session_state.update({"document_id": None, "collection_name": None})
    monkeypatch.setattr(
        app,
        "get_vector_store",
        lambda name: (_ for _ in ()).throw(AssertionError("must not open a store")),
    )

    # A False return is what keeps the sidebar from rerunning: an
    # unconditional st.rerun() after a failed reset discarded this
    # run's output, so the warning above never reached the user.
    assert app.reset_current_document() is False

    assert any(name == "warning" for name, _ in app.st.calls)


def test_reset_failure_keeps_document_state(monkeypatch, indexed_state):
    class _FailingStore:
        def delete(self, where=None, **kwargs):
            raise RuntimeError("Chroma is down")

    monkeypatch.setattr(app, "get_vector_store", lambda name: _FailingStore())

    assert app.reset_current_document() is False

    # The document must stay indexed when the delete itself fails;
    # silently clearing the session state would orphan the chunks.
    assert indexed_state["document_id"] == "doc-123"
    assert indexed_state["collection_name"] == "pdf_abc"
    assert any(name == "error" for name, _ in app.st.calls)


def test_reset_rotates_the_uploader_key(monkeypatch, indexed_state):
    # Clearing indexed_upload alone does not stop a re-index: the file
    # uploaders keep their values across the rerun (same widget keys),
    # so render_upload_area sees the same file and runs the whole
    # pipeline again, silently undoing the reset. The reset must rotate
    # the uploader keys so both widgets come back empty.
    store = _FakeStore()
    monkeypatch.setattr(app, "get_vector_store", lambda name: store)
    indexed_state["upload_nonce"] = 2

    assert app.reset_current_document() is True

    assert indexed_state["upload_nonce"] == 3


def test_reset_without_nonce_key_still_rotates(monkeypatch, indexed_state):
    # Tests build session state by hand, and older state has no nonce:
    # the reset must not KeyError, it starts from 0.
    store = _FakeStore()
    monkeypatch.setattr(app, "get_vector_store", lambda name: store)
    assert "upload_nonce" not in indexed_state

    assert app.reset_current_document() is True

    assert indexed_state["upload_nonce"] == 1


def test_reset_clears_a_remembered_failed_upload(monkeypatch, indexed_state):
    # render_upload_area silently skips an upload whose signature
    # matches failed_upload (so a bad PDF is not retried on every
    # rerun). Reset is the user's explicit start-over: if the
    # remembered failure survived it, re-uploading that same PDF
    # after the reset did nothing at all — no indexing, no error —
    # even once the original failure cause (e.g. a down Ollama
    # server) was fixed.
    store = _FakeStore()
    monkeypatch.setattr(app, "get_vector_store", lambda name: store)
    indexed_state["failed_upload"] = "failed-signature"

    assert app.reset_current_document() is True

    assert indexed_state["failed_upload"] is None


def test_drop_superseded_collection_deletes_the_old_one(monkeypatch):
    deleted = []
    monkeypatch.setattr(app, "delete_collection", lambda name: deleted.append(name))

    app._drop_superseded_collection("pdf_aaa", "pdf_bbb")

    assert deleted == ["pdf_aaa"]


def test_drop_superseded_collection_skips_same_or_missing_collection(monkeypatch):
    deleted = []
    monkeypatch.setattr(app, "delete_collection", lambda name: deleted.append(name))

    # Re-uploading the same PDF yields the same collection name; deleting
    # it would wipe the index that is still in use.
    app._drop_superseded_collection("pdf_aaa", "pdf_aaa")
    app._drop_superseded_collection(None, "pdf_bbb")
    app._drop_superseded_collection("", "pdf_bbb")

    assert deleted == []


def test_drop_superseded_collection_failure_does_not_raise(monkeypatch):
    # Cleanup must never block the new document: a backend failure here
    # just leaves the old collection on disk until the next upload.
    def failing_delete(name):
        raise RuntimeError("Chroma is down")

    monkeypatch.setattr(app, "delete_collection", failing_delete)

    app._drop_superseded_collection("pdf_aaa", "pdf_bbb")


class _Doc:
    """Minimal stand-in for a retrieved LangChain document."""

    def __init__(self, text, metadata):
        self.page_content = text
        self.metadata = metadata


def test_render_retrieved_chunks_tolerates_none_metadata():
    # A chunk with metadata=None used to crash the chat render with
    # AttributeError on chunk.metadata.get(...).
    app.st.calls.clear()

    app.render_retrieved_chunks([_Doc("hello", None)])

    assert any(
        name == "markdown" and "unknown" in args[0].lower()
        for name, args in app.st.calls
    )


def test_render_retrieved_chunks_tolerates_dict_chunks():
    # A JSON retriever hands back plain dicts instead of LangChain
    # Documents; attribute access on one crashed the chat render with
    # AttributeError on chunk.metadata. A non-dict metadata value
    # crashed the same way on .get().
    app.st.calls.clear()

    app.render_retrieved_chunks(
        [
            {"page_content": "hello", "metadata": {"page_number": 2}},
            _Doc("world", "stray-string"),
        ]
    )

    assert any(
        name == "markdown" and "Page 2" in args[0]
        for name, args in app.st.calls
    )
    assert any(
        name == "markdown" and "unknown" in args[0].lower()
        for name, args in app.st.calls
    )
    assert ("write", ("hello",)) in app.st.calls
    assert ("write", ("world",)) in app.st.calls


def test_answer_user_question_tolerates_none_metadata(monkeypatch):
    # A retrieved doc with metadata=None used to crash the page-alias
    # loop with TypeError ("page" not in None) before the LLM ran.
    from types import SimpleNamespace

    class _Store:
        def similarity_search(self, question, k, filter):
            assert filter == {"document_id": "doc-123"}
            return [_Doc("chunk one", None), _Doc("chunk two", {"page_number": 3})]

    app.st.session_state.clear()
    app.st.session_state.update(
        {"document_id": "doc-123", "vector_store": _Store()}
    )
    monkeypatch.setattr(app, "get_llm", lambda settings: object())
    monkeypatch.setattr(
        app,
        "answer_question",
        lambda question, docs, llm: {"answer": "done", "source_pages": [3]},
    )

    result = app.answer_user_question("What is this?", SimpleNamespace(top_k=2))

    assert result["answer"] == "done"
    assert result["source_pages"] == [3]
    # The None metadata was normalised, and the page_number alias applied.
    assert result["chunks"][0].metadata == {}
    assert result["chunks"][1].metadata == {"page_number": 3, "page": 3}


def test_render_retrieved_chunks_normalises_page_numbers():
    # The prompt builder cites an integral float (3.0) as "[Page 3]"
    # and a non-page as "[Page unknown]", but the retrieved-chunks
    # renderer printed the raw value, so the same chunk showed as
    # "Page 3.0" here and "Page None" when the metadata carried an
    # explicit null page_number.
    app.st.calls.clear()

    app.render_retrieved_chunks(
        [
            {"page_content": "a", "metadata": {"page_number": 3.0}},
            {"page_content": "b", "metadata": {"page_number": None}},
            {"page_content": "c", "metadata": {"page": "5"}},
            {"page_content": "d", "metadata": {"page_number": "abc"}},
            {"page_content": "e", "metadata": {"page_number": "3.0"}},
        ]
    )

    headers = [args[0] for name, args in app.st.calls if name == "markdown"]
    assert "**Chunk 1 | Page 3**" in headers
    assert "**Chunk 2 | Page unknown**" in headers
    assert "**Chunk 3 | Page 5**" in headers
    assert "**Chunk 4 | Page unknown**" in headers
    assert "**Chunk 5 | Page 3**" in headers


def test_main_reports_invalid_configuration_cleanly(monkeypatch):
    """A typo'd .env value must show a clear error, not a traceback page.

    get_settings() raises ValueError on a bad value (e.g. CHUNK_SIZE=abc
    or an unknown provider); main() used to let it escape, so Streamlit
    showed a raw traceback instead of naming the bad setting.
    """
    # Patch app.st directly: other test modules install their own fake
    # streamlit first, so the app module may be bound to one without
    # set_page_config.
    calls = []

    class _MainFakeStreamlit:
        def set_page_config(self, *args, **kwargs):
            calls.append(("set_page_config", args))

        def error(self, *args, **kwargs):
            calls.append(("error", args))

    monkeypatch.setattr(app, "st", _MainFakeStreamlit())

    def _bad_settings():
        raise ValueError("CHUNK_SIZE must be positive, got -1.")

    monkeypatch.setattr(app, "get_settings", _bad_settings)

    app.main()  # must not raise

    assert any(name == "set_page_config" for name, _ in calls)
    errors = [args for name, args in calls if name == "error"]
    assert len(errors) == 1
    assert "Invalid configuration" in errors[0][0]
    assert "CHUNK_SIZE must be positive" in errors[0][0]


def test_render_retrieved_chunks_unset_page_key_does_not_shadow_real_page():
    # A JSON retriever can carry both keys with one unset: an explicit
    # page_number=None beside a real page=3 rendered "Page unknown"
    # here even though build_context cited the chunk as page 3, because
    # dict.get only falls back when the key is absent. rag_chain's
    # _doc_page already tries each key until one parses; do the same.
    app.st.calls.clear()

    app.render_retrieved_chunks(
        [
            {"page_content": "a", "metadata": {"page_number": None, "page": 3}},
            {"page_content": "b", "metadata": {"page_number": 5, "page": "abc"}},
            {"page_content": "c", "metadata": {"page_number": None, "page": None}},
        ]
    )

    headers = [args[0] for name, args in app.st.calls if name == "markdown"]
    assert "**Chunk 1 | Page 3**" in headers
    assert "**Chunk 2 | Page 5**" in headers
    assert "**Chunk 3 | Page unknown**" in headers


def test_render_retrieved_chunks_unset_page_content_does_not_shadow_real_text():
    # A JSON chunk with page_content=None beside a real text rendered
    # as an empty chunk here even though the prompt cited it, and a
    # non-string page_content rendered as a bare number.
    app.st.calls.clear()

    app.render_retrieved_chunks(
        [
            {"page_content": None, "text": "real text", "metadata": {"page": 3}},
            {"page_content": 123, "text": "number-shadowed", "metadata": {"page": 4}},
            {"page_content": "primary", "text": "secondary", "metadata": {"page": 5}},
        ]
    )

    written = [args[0] for name, args in app.st.calls if name == "write"]
    assert written == ["real text", "number-shadowed", "primary"]


def test_source_badges_only_render_real_pages_once():
    # format_final_answer hands over sorted unique ints, but a restored
    # chat message can carry JSON leftovers: repeats, 3.0, "4", None, -1
    # and True rendered as duplicate / "Page None" / "Page True" pills,
    # and a string page was injected into the raw HTML unescaped. Keep
    # only real pages, deduped and sorted.
    html = app.source_badges([3, 3, 3.0, "4", None, -1, True, "<b>x</b>"])

    assert html.count("Page 3</span>") == 1
    assert "Page 4</span>" in html
    assert "None" not in html
    assert "True" not in html
    assert "<b>x</b>" not in html
    assert html.index("Page 3") < html.index("Page 4")


def test_source_badges_treats_bare_string_as_one_page():
    # A bare string is one page value, not an iterable of pages:
    # iterating "12" invented pills for pages 1 and 2.
    html = app.source_badges("12")

    assert "Page 12</span>" in html
    assert "Page 1</span>" not in html
    assert "Page 2</span>" not in html
    assert "No source pages" in app.source_badges([None, "abc"])
    assert "No source pages" in app.source_badges(None)
