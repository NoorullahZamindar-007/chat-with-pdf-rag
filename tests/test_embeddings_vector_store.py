import sys
import types
from types import SimpleNamespace

import pytest


def test_get_settings_reads_embedding_env(monkeypatch):  
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("SENTENCE_TRANSFORMER_MODEL", "sentence-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")   
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")    
    monkeypatch.setenv("CHROMA_PERSIST_DIR", "custom_chroma")
    monkeypatch.setenv("TOP_K", "7")
 
    from src.config import get_settings
 
    settings = get_settings()
    assert settings.embedding_provider == "ollama"
    assert settings.sentence_transformer_model == "sentence-model"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert str(settings.chroma_persist_dir).endswith("custom_chroma")
    assert settings.top_k == 7


def test_embedding_key_includes_chunk_settings():
    # Imported from src.utils, not app: app imports streamlit at module
    # level, which used to fail this pure-function test wherever
    # streamlit was not installed.
    from src.utils import embedding_key

    base = SimpleNamespace(
        embedding_provider="sentence-transformers",
        sentence_transformer_model="sentence-model",
        ollama_embed_model="nomic-embed-text",
        chunk_size=900,
        chunk_overlap=180,
    )
    changed = SimpleNamespace(**{**base.__dict__, "chunk_overlap": 90})

    assert embedding_key(base) == "sentence-transformers:sentence-model:chunk-900:overlap-180"
    assert embedding_key(base) != embedding_key(changed)


def test_embedding_key_normalises_provider_case_and_alias():
    # get_embedding_function accepts "Ollama" and "huggingface" as the
    # same providers as "ollama" and "sentence-transformers"; the key
    # must agree, or the same config keys a different (mislabelled)
    # collection and switching capitalisation orphans the first one.
    from src.utils import embedding_key

    base = SimpleNamespace(
        embedding_provider="sentence-transformers",
        sentence_transformer_model="sentence-model",
        ollama_embed_model="nomic-embed-text",
        chunk_size=900,
        chunk_overlap=180,
    )
    ollama = SimpleNamespace(**{**base.__dict__, "embedding_provider": "Ollama"})
    ollama_lower = SimpleNamespace(**{**base.__dict__, "embedding_provider": "ollama"})
    huggingface = SimpleNamespace(**{**base.__dict__, "embedding_provider": "HuggingFace"})
    sentence_underscore = SimpleNamespace(
        **{**base.__dict__, "embedding_provider": "sentence_transformers"}
    )

    assert embedding_key(ollama) == embedding_key(ollama_lower)
    assert embedding_key(ollama) == "ollama:nomic-embed-text:chunk-900:overlap-180"
    assert embedding_key(huggingface) == embedding_key(base)
    assert embedding_key(sentence_underscore) == embedding_key(base)
    # get_embedding_function strips padding too: " ollama " used the
    # Ollama model but keyed a sentence-model collection.
    padded_ollama = SimpleNamespace(**{**base.__dict__, "embedding_provider": " ollama "})
    padded_huggingface = SimpleNamespace(**{**base.__dict__, "embedding_provider": " huggingface "})
    assert embedding_key(padded_ollama) == embedding_key(ollama_lower)
    assert embedding_key(padded_huggingface) == embedding_key(base)
    # The model is stripped the same way: a padded model keyed
    # "ollama: nomic-embed-text :...", orphaning the collection the
    # same model unpadded had already indexed.
    padded_model = SimpleNamespace(
        **{**base.__dict__, "embedding_provider": "ollama",
           "ollama_embed_model": " nomic-embed-text "}
    )
    assert embedding_key(padded_model) == embedding_key(ollama_lower)

def test_get_embedding_function_uses_huggingface(monkeypatch):
    created = {}

    class FakeHuggingFaceEmbeddings:
        def __init__(self, model_name):
            created["model_name"] = model_name
 
    module = types.ModuleType("langchain_huggingface")
    module.HuggingFaceEmbeddings = FakeHuggingFaceEmbeddings
    monkeypatch.setitem(sys.modules, "langchain_huggingface", module) 

    from src.embeddings import get_embedding_function

    settings = SimpleNamespace(
        embedding_provider="sentence-transformers",
        sentence_transformer_model="sentence-transformers/all-MiniLM-L6-v2",
        ollama_base_url="http://localhost:11434",
        ollama_embed_model="nomic-embed-text",
    )

    get_embedding_function(settings)

    assert created["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_get_embedding_function_rejects_unknown_provider():
    from src.embeddings import get_embedding_function

    settings = SimpleNamespace(embedding_provider="bad-provider")

    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        get_embedding_function(settings)


def test_get_embedding_function_rejects_non_string_provider():
    from src.embeddings import get_embedding_function

    settings = SimpleNamespace(embedding_provider="sentence-transformers")

    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        get_embedding_function(settings, provider=123)
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        get_embedding_function(SimpleNamespace(embedding_provider=None))
    # An explicit blank/falsy provider is not an omitted one: "" used
    # to fall through `provider or settings...` and silently build
    # the configured embedding function, while "   " correctly raised.
    for blank in ("", False, 0):
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            get_embedding_function(settings, provider=blank)


def test_collection_name_for_hash_rejects_missing_hash():
    from src.vector_store import collection_name_for_hash

    with pytest.raises(ValueError, match="file_hash must be a non-empty string"):
        collection_name_for_hash(None)
    with pytest.raises(ValueError, match="file_hash must be a non-empty string"):
        collection_name_for_hash(123)
    with pytest.raises(ValueError, match="file_hash must be a non-empty string"):
        collection_name_for_hash("   ")


def test_collection_name_for_hash_uses_first_16_chars():
    from src.vector_store import collection_name_for_hash

    assert collection_name_for_hash("abcdef0123456789abcdef") == "pdf_abcdef0123456789"
    assert collection_name_for_hash("abc") == "pdf_abc"


def test_add_chunks_to_vector_store_skips_duplicate_ids(monkeypatch):
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []
            self.persisted = False

        def get(self, ids):
            return {"ids": ["doc_page_1_chunk_0"]}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            self.persisted = True

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda collection_name: store)

    chunks = [
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_0",
            text="duplicate",
            metadata={"document_id": "doc"},
        ),
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_1",
            text="new text",
            metadata={"document_id": "doc"},
        ),
    ]

    added_ids = vector_store.add_chunks_to_vector_store(chunks, "pdf_docs")

    assert added_ids == ["doc_page_1_chunk_1"]
    assert store.added[0][0] == ["new text"]
    assert store.added[0][2] == ["doc_page_1_chunk_1"]
    assert store.persisted is True


def test_retrieve_relevant_chunks_filters_by_document_id(monkeypatch):
    from src import retriever

    class FakeStore:
        def similarity_search_with_relevance_scores(self, question, k, filter):
            self.question = question
            self.k = k
            self.filter = filter
            doc = SimpleNamespace(
                page_content="answer text",
                metadata={"document_id": "doc", "page_number": 4, "chunk_id": "c1"},
            )
            return [(doc, 0.82)]

    store = FakeStore()
    monkeypatch.setattr(retriever, "get_vector_store", lambda collection_name: store)

    results = retriever.retrieve_relevant_chunks(
        question="What is covered?",  
        collection_name="pdf_docs",
        document_id="doc",
        top_k=3,
    )

    assert store.filter == {"document_id": "doc"}
    assert store.k == 3 
    assert results == [
        {
            "text": "answer text",
            "page_number": 4, 
            "similarity_score": 0.82,
            "metadata": {"document_id": "doc", "page_number": 4, "chunk_id": "c1"},
        }
    ]


def test_add_chunks_to_vector_store_drops_in_batch_duplicate_ids(monkeypatch):
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda collection_name: store)

    chunks = [
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_0",
            text="first copy",
            metadata={"document_id": "doc"},
        ),
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_0",
            text="second copy, same id",
            metadata={"document_id": "doc"},
        ),
    ]

    added_ids = vector_store.add_chunks_to_vector_store(chunks, "pdf_docs")

    assert added_ids == ["doc_page_1_chunk_0"]
    assert store.added[0][0] == ["first copy"]
    assert store.added[0][2] == ["doc_page_1_chunk_0"]


def test_delete_collection_deletes_the_named_collection(monkeypatch):
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.deleted_collections = []

        def delete_collection(self):
            self.deleted_collections.append(True)

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda name: store)

    vector_store.delete_collection("pdf_abc_12345678")

    assert store.deleted_collections == [True]


def test_add_chunks_reports_a_failed_existing_id_check(monkeypatch):
    from src import vector_store

    class FailingStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            raise RuntimeError("Chroma is down")

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FailingStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda collection_name: store)

    chunks = [
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_0",
            text="some text",
            metadata={"document_id": "doc"},
        ),
    ]

    # A failed ID check used to be swallowed (empty set returned), so
    # every chunk was re-added and the failure surfaced later as a
    # confusing duplicate-ID error instead of the real Chroma problem.
    # Nothing may be written when the check itself fails.
    with pytest.raises(RuntimeError, match="Could not check existing chunk IDs"):
        vector_store.add_chunks_to_vector_store(chunks, "pdf_docs")
    assert store.added == []


def test_add_chunks_reports_a_malformed_existing_id_reply(monkeypatch):
    from src import vector_store

    class MalformedStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return ["not", "a", "dict"]

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = MalformedStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda collection_name: store)

    chunks = [
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_0",
            text="some text",
            metadata={"document_id": "doc"},
        ),
    ]

    # A backend reply that is not a dict used to escape .get as a bare
    # AttributeError instead of the loud "Could not check" error, so
    # the failure surfaced later as a confusing duplicate-ID error.
    # Nothing may be written when the reply cannot be read.
    with pytest.raises(RuntimeError, match="Could not check existing chunk IDs"):
        vector_store.add_chunks_to_vector_store(chunks, "pdf_docs")
    assert store.added == []


def test_index_documents_stores_chunk_id_in_metadata(monkeypatch):
    """Chunks indexed through the compat path must carry chunk_id in metadata.

    The main add_chunks_to_vector_store path stores chunk_id in the
    metadata it writes, but index_documents did not, so chunks indexed
    here came back from retrieval without a chunk_id in metadata.
    """
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FakeStore()

    docs = [
        SimpleNamespace(page_content="hello", metadata={"document_id": "doc"}),
    ]

    vector_store.index_documents(store, docs, "pdf_docs")

    assert store.added[0][1] == [{"document_id": "doc", "chunk_id": "pdf_docs_0"}]
    assert store.added[0][2] == ["pdf_docs_0"]


def test_add_chunks_to_vector_store_tolerates_non_dict_metadata(monkeypatch):
    # A chunk can carry a non-dict metadata value (a stray string from
    # a JSON retriever, for example); dict() on it used to raise
    # ValueError/TypeError and lose the whole index batch instead of
    # storing the chunk with only its chunk_id in metadata.
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda collection_name: store)

    chunks = [
        SimpleNamespace(
            chunk_id="doc_page_1_chunk_0",
            text="some text",
            metadata="page 1",
        ),
    ]

    added_ids = vector_store.add_chunks_to_vector_store(chunks, "pdf_docs")

    assert added_ids == ["doc_page_1_chunk_0"]
    assert store.added[0][1] == [{"chunk_id": "doc_page_1_chunk_0"}]


def test_add_chunks_to_vector_store_indexes_plain_dict_chunks(monkeypatch):
    # Plain-dict chunks (from a JSON retriever) carry their text under
    # "page_content"/"text" keys, their metadata under "metadata" and
    # their id under "chunk_id": getattr on a dict used to return ""
    # for the text, so every dict chunk was skipped as empty and never
    # indexed — the same tolerance the retriever now applies.
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda collection_name: store)

    chunks = [
        {
            "page_content": "dict text",
            "chunk_id": "doc_page_1_chunk_0",
            "metadata": {"document_id": "doc", "page_number": 1},
        },
        {
            "text": "text-key chunk",
            "metadata": {"document_id": "doc", "page_number": 2, "chunk_id": "doc_page_2_chunk_0"},
        },
        # An unset page_content beside a real text used to be skipped
        # as empty and never indexed: dict.get only falls back when
        # the key is absent.
        {
            "page_content": None,
            "text": "shadowed text",
            "metadata": {"document_id": "doc", "page_number": 3, "chunk_id": "doc_page_3_chunk_0"},
        },
    ]

    added_ids = vector_store.add_chunks_to_vector_store(chunks, "pdf_docs")

    assert added_ids == ["doc_page_1_chunk_0", "doc_page_2_chunk_0", "doc_page_3_chunk_0"]
    assert store.added[0][0] == ["dict text", "text-key chunk", "shadowed text"]
    assert store.added[0][1][0]["document_id"] == "doc"
    assert store.added[0][1][1]["chunk_id"] == "doc_page_2_chunk_0"


def test_get_embedding_function_strips_whitespace_from_provider(monkeypatch):
    # Config values are stripped at load, but a direct caller can pass
    # " ollama " (pasted, like .env values): without the strip it fell
    # through to "Unsupported embedding provider" instead of matching.
    # Stub the langchain_ollama import so the test does not need the
    # real embedding backend installed.
    import sys
    import types

    from src.embeddings import get_embedding_function

    captured = {}

    class FakeOllamaEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = types.ModuleType("langchain_ollama")
    module.OllamaEmbeddings = FakeOllamaEmbeddings
    monkeypatch.setitem(sys.modules, "langchain_ollama", module)

    settings = SimpleNamespace(
        embedding_provider="sentence-transformers",
        sentence_transformer_model="sentence-model",
        ollama_embed_model="nomic-embed-text",
        ollama_base_url="http://localhost:11434",
    )

    fn = get_embedding_function(settings, provider=" Ollama ")

    assert isinstance(fn, FakeOllamaEmbeddings)
    assert captured["model"] == "nomic-embed-text"
    assert captured["base_url"] == "http://localhost:11434"


def test_get_embedding_function_strips_model_and_rejects_blank_model(monkeypatch):
    # The provider was stripped but the model was passed verbatim, so
    # a padded model name reached the backend (which cannot load it)
    # while embedding_key now keys the stripped name. A blank model
    # likewise failed deep in the backend instead of here, where
    # embedding_key already rejects it.
    from src.embeddings import get_embedding_function

    captured = {}

    class FakeOllamaEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = types.ModuleType("langchain_ollama")
    module.OllamaEmbeddings = FakeOllamaEmbeddings
    monkeypatch.setitem(sys.modules, "langchain_ollama", module)

    settings = SimpleNamespace(
        embedding_provider="ollama",
        sentence_transformer_model="sentence-model",
        ollama_embed_model=" nomic-embed-text ",
        ollama_base_url="http://localhost:11434",
    )
    get_embedding_function(settings)
    assert captured["model"] == "nomic-embed-text"

    for bad_model in ("", "   ", None, 123):
        settings.ollama_embed_model = bad_model
        with pytest.raises(ValueError, match="embedding model must not be blank"):
            get_embedding_function(settings)


def test_vector_store_rejects_blank_collection_name():
    # A blank name used to fail deep in Chroma (or, with Chroma
    # uninstalled, escape as the missing-dependency error); it must
    # fail here, before any backend call, so this test needs no Chroma.
    from src.vector_store import (
        add_chunks_to_vector_store,
        delete_collection,
        get_vector_store,
    )

    for blank in ("", "   "):
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            get_vector_store(blank)
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            delete_collection(blank)
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            add_chunks_to_vector_store(
                [SimpleNamespace(text="hello", metadata={})], blank
            )


def test_vector_store_rejects_a_non_string_collection_name():
    # A bool/list name is truthy, so it passed the old blank check
    # (which only tested `not name or not str(name).strip()`) and
    # reached Chroma verbatim, failing deep in the backend — or, with
    # Chroma uninstalled, escaping as the missing-dependency error.
    # The retriever already rejects these as not-a-name; the write
    # path must agree.
    from src.vector_store import (
        add_chunks_to_vector_store,
        delete_collection,
        get_vector_store,
        index_documents,
    )

    for bad_name in (True, ["pdf_docs"], {"name": "pdf_docs"}):
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            get_vector_store(bad_name)
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            delete_collection(bad_name)
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            add_chunks_to_vector_store(
                [SimpleNamespace(text="hello", metadata={})], bad_name
            )
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            index_documents(
                object(),
                [SimpleNamespace(page_content="hello", metadata={})],
                bad_name,
            )


def test_vector_store_strips_a_padded_collection_name(monkeypatch, tmp_path):
    # The retriever strips a padded collection name before lookup, so
    # retrieval of " pdf_docs " worked while indexing under the same
    # padded name passed it to Chroma verbatim (whose collection
    # names cannot contain spaces) and failed deep in the backend.
    # Both paths must name the same collection, and the fallback
    # chunk IDs minted from the name must not carry the padding.
    import sys
    import types

    from src import vector_store

    captured = {}

    class FakeChroma:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    module = types.ModuleType("langchain_chroma")
    module.Chroma = FakeChroma
    monkeypatch.setitem(sys.modules, "langchain_chroma", module)

    vector_store.get_vector_store(
        " pdf_docs ",
        embedding_function=object(),
        persist_directory=tmp_path,
    )

    assert captured["collection_name"] == "pdf_docs"

    class FakeStore:
        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            captured["ids"] = ids

        def persist(self):
            pass

    opened = []
    monkeypatch.setattr(
        vector_store,
        "get_vector_store",
        lambda name: opened.append(name) or FakeStore(),
    )
    chunk = SimpleNamespace(text="hello", metadata={})

    assert vector_store.add_chunks_to_vector_store([chunk], " pdf_docs ") == [
        "pdf_docs_0"
    ]
    assert opened == ["pdf_docs"]


def test_indexing_accepts_a_generator_of_chunks(monkeypatch):
    # A caller streaming chunks from a pipeline passes a generator: the
    # ID pass exhausted it and zip(strict=True) then raised a bare
    # ValueError, indexing nothing.
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda name: store)
    chunks = (SimpleNamespace(text=f"text {i}", metadata={}) for i in range(3))
    assert vector_store.add_chunks_to_vector_store(chunks, "pdf_docs") == [
        "pdf_docs_0", "pdf_docs_1", "pdf_docs_2",
    ]

    store2 = FakeStore()
    docs = (SimpleNamespace(page_content=f"doc {i}", metadata={}) for i in range(2))
    vector_store.index_documents(store2, docs, "pdf_docs")
    assert store2.added[0][2] == ["pdf_docs_0", "pdf_docs_1"]


def test_indexing_skips_whitespace_only_and_non_string_chunk_text(monkeypatch):
    # Empty-text chunks were already skipped, but whitespace-only text
    # was embedded and stored even though the prompt builder skips it,
    # and a non-string text (123) reached Chroma's add_texts, which
    # expects strings. Both indexing paths must skip them and keep
    # only the real chunk.
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    chunks = [
        SimpleNamespace(chunk_id="blank", text="  \n ", metadata={}),
        SimpleNamespace(chunk_id="number", text=123, metadata={}),
        SimpleNamespace(chunk_id="real", text="real text", metadata={}),
    ]
    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda name: store)
    assert vector_store.add_chunks_to_vector_store(chunks, "pdf_docs") == ["real"]
    assert store.added[0][0] == ["real text"]

    store2 = FakeStore()
    vector_store.index_documents(store2, chunks, "pdf_docs")
    assert store2.added[0][0] == ["real text"]
    assert store2.added[0][2] == ["real"]


def test_indexing_normalises_non_string_chunk_ids(monkeypatch):
    # A list chunk_id (from a JSON retriever) used to crash the in-batch
    # dedupe with "unhashable type: 'list'" and lose the whole batch, an
    # int id reached Chroma's add_texts (which expects string ids), and
    # a padded/blank id was stored verbatim. Both indexing paths must
    # normalise ids the way the chunker normalises document_id, and the
    # metadata copy must be the resolved id actually stored.
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    chunks = [
        {"chunk_id": ["x"], "text": "list id", "metadata": {}},
        {"chunk_id": 123, "text": "int id", "metadata": {}},
        {"chunk_id": "  padded  ", "text": "padded id", "metadata": {}},
        {"chunk_id": "   ", "text": "blank id", "metadata": {"chunk_id": "meta-id"}},
        {"chunk_id": "real", "text": "bad metadata id", "metadata": {"chunk_id": ["x"]}},
    ]
    expected_ids = ["pdf_docs_0", "123", "padded", "meta-id", "real"]

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda name: store)
    assert vector_store.add_chunks_to_vector_store(chunks, "pdf_docs") == expected_ids
    assert [meta["chunk_id"] for meta in store.added[0][1]] == expected_ids

    store2 = FakeStore()
    vector_store.index_documents(store2, chunks, "pdf_docs")
    assert store2.added[0][2] == expected_ids
    assert [meta["chunk_id"] for meta in store2.added[0][1]] == expected_ids


def test_embedding_key_rejects_bad_provider_and_model():
    # A non-string provider crashed embedding_key on .strip() with a
    # bare AttributeError, and a blank/unknown provider or a missing
    # model keyed a collection (":sentence-model:...", "ollama:None:...")
    # that get_embedding_function would never open. Reject them with
    # the same clear errors instead of minting an orphan collection.
    from src.utils import embedding_key

    base = SimpleNamespace(
        embedding_provider="ollama",
        sentence_transformer_model="sentence-model",
        ollama_embed_model="nomic-embed-text",
        chunk_size=900,
        chunk_overlap=180,
    )
    for bad_provider in (None, 123, "", "   ", "cohere"):
        settings = SimpleNamespace(**{**base.__dict__, "embedding_provider": bad_provider})
        with pytest.raises(ValueError, match="Unsupported embedding provider"):
            embedding_key(settings)
    for bad_model in (None, 123, "", "   "):
        settings = SimpleNamespace(**{**base.__dict__, "ollama_embed_model": bad_model})
        with pytest.raises(ValueError, match="embedding model must not be blank"):
            embedding_key(settings)
    assert embedding_key(base) == "ollama:nomic-embed-text:chunk-900:overlap-180"


def test_indexing_drops_non_scalar_metadata_values(monkeypatch):
    # Chroma metadata values must be scalars under string keys, but a
    # JSON chunk's None/list/dict values (and non-finite floats) used
    # to reach add_texts verbatim and fail the whole index batch deep
    # in the backend. Drop only the entries Chroma cannot store; the
    # scalar document_id/page_number retrieval relies on must survive.
    from src import vector_store

    class FakeStore:
        def __init__(self):
            self.added = []

        def get(self, ids):
            return {"ids": []}

        def add_texts(self, texts, metadatas, ids):
            self.added.append((texts, metadatas, ids))

        def persist(self):
            pass

    store = FakeStore()
    monkeypatch.setattr(vector_store, "get_vector_store", lambda name: store)
    chunk = {
        "text": "hello",
        "chunk_id": "c1",
        "metadata": {
            "document_id": "doc",
            "page_number": 3,
            "score": 0.5,
            "tags": ["a"],
            "note": None,
            "nested": {"x": 1},
            "nan_score": float("nan"),
            "inf_score": float("inf"),
            7: "non-string key",
        },
    }

    assert vector_store.add_chunks_to_vector_store([chunk], "pdf_docs") == ["c1"]
    assert store.added[0][1] == [
        {"document_id": "doc", "page_number": 3, "score": 0.5, "chunk_id": "c1"}
    ]

    store2 = FakeStore()
    vector_store.index_documents(store2, [chunk], "pdf_docs")
    assert store2.added[0][1] == store.added[0][1]


def test_vector_store_rejects_non_finite_float_collection_and_chunk_ids(monkeypatch):
    # inf/nan stringified to "inf"/"nan": a collection was minted under
    # that name and every non-finite chunk id collided into one stored
    # id, instead of rejecting/falling back like other non-ids.
    from src import vector_store

    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="collection_name must not be blank"):
            vector_store.get_vector_store(bad)
        assert vector_store._normalised_chunk_id(bad) is None
