import csv
import json

import pytest


def _write_qa_file(tmp_path, lines):
    qa_file = tmp_path / "sample_qa.jsonl"
    qa_file.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return qa_file


def test_load_qa_file_rejects_non_string_question(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = _write_qa_file(
        tmp_path,
        [{"question": 123, "reference_answer": "It is on page two."}],
    )

    # A numeric question passes the presence check but crashes later
    # in the retriever on question.strip(); it is rejected here with
    # the line number instead.
    with pytest.raises(ValueError, match="question.*line 1"):
        _load_qa_file(str(qa_file))


def test_load_qa_file_rejects_blank_question(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = _write_qa_file(
        tmp_path,
        [{"question": "   ", "reference_answer": "It is on page two."}],
    )

    # A blank string passes the type check but dies later inside
    # retrieve_relevant_chunks ("question must not be blank") — after
    # the LLM client was built and earlier rows already processed.
    with pytest.raises(ValueError, match="question.*non-blank.*line 1"):
        _load_qa_file(str(qa_file))


def test_load_qa_file_rejects_blank_reference_answer(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = _write_qa_file(
        tmp_path,
        [{"question": "Where is it?", "reference_answer": "  "}],
    )

    with pytest.raises(ValueError, match="reference_answer.*non-blank.*line 1"):
        _load_qa_file(str(qa_file))


def test_load_qa_file_tolerates_utf8_bom(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = tmp_path / "sample_qa.jsonl"
    qa_file.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {"question": "What?", "reference_answer": "This."}
        ).encode("utf-8")
    )

    # A QA file saved by Excel/Windows editors often starts with a BOM;
    # plain utf-8 leaves \ufeff on line 1 and json.loads fails with
    # "Invalid JSON on line 1".
    assert _load_qa_file(str(qa_file))[0]["question"] == "What?"


def test_load_qa_file_rejects_empty_file(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = tmp_path / "empty_qa.jsonl"
    qa_file.write_text("\n\n   \n", encoding="utf-8")

    # A file of only blank lines otherwise "passes" with all-zero
    # metrics and a header-only CSV — a vacuous eval that looks like
    # a successful run.
    with pytest.raises(ValueError, match="contains no examples"):
        _load_qa_file(str(qa_file))


def test_load_qa_file_rejects_unreadable_file(tmp_path):
    from src.evaluation import _load_qa_file

    # A directory passes the exists check and then escaped path.open
    # as a raw IsADirectoryError; it must fail as a problem with the
    # QA file itself, naming the path.
    with pytest.raises(ValueError, match="Could not read evaluation QA file"):
        _load_qa_file(str(tmp_path))


def test_load_qa_file_rejects_non_string_reference_answer(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = _write_qa_file(
        tmp_path,
        [{"question": "Where is it?", "reference_answer": 42}],
    )

    with pytest.raises(ValueError, match="reference_answer.*line 1"):
        _load_qa_file(str(qa_file))


def test_load_qa_file_coerces_scalar_expected_pages(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = _write_qa_file(
        tmp_path,
        [
            {
                "question": "Where is it?",
                "reference_answer": "On page three.",
                "expected_pages": 3,
            }
        ],
    )

    # A single page number instead of a list is a natural authoring
    # mistake; it becomes a one-page list instead of crashing the
    # eval run in _unique_ints.
    assert _load_qa_file(str(qa_file))[0]["expected_pages"] == [3]


def test_load_qa_file_rejects_non_list_expected_pages(tmp_path):
    from src.evaluation import _load_qa_file

    qa_file = _write_qa_file(
        tmp_path,
        [
            {
                "question": "Where is it?",
                "reference_answer": "On page three.",
                "expected_pages": {"page": 3},
            }
        ],
    )

    with pytest.raises(ValueError, match="expected_pages.*line 1"):
        _load_qa_file(str(qa_file))


def test_run_basic_evaluation_saves_csv_and_metrics(tmp_path, monkeypatch):
    from src import evaluation

    qa_file = tmp_path / "sample_qa.jsonl"
    qa_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "question": "Where is the refund policy?",
                        "reference_answer": "It is on page two.",
                        "expected_pages": [2],
                    }
                ),
                json.dumps(
                    {
                        "question": "What is the warranty?",
                        "reference_answer": "Warranty details are on page nine.",
                        "expected_pages": [9],
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    output_file = tmp_path / "eval_results.csv"
    monkeypatch.setattr(evaluation, "EVAL_RESULTS_FILE", output_file)

    def fake_retrieve_relevant_chunks(question, collection_name, document_id, top_k=5):
        if "refund" in question:
            return [
                {
                    "text": "Refunds are described here.",
                    "page_number": 2,
                    "similarity_score": 0.91,
                    "metadata": {"document_id": document_id, "page_number": 2},
                }
            ]
        return [
            {
                "text": "Unrelated content.",
                "page_number": 3,
                "similarity_score": 0.22,
                "metadata": {"document_id": document_id, "page_number": 3},
            }
        ]

    def fake_answer_question(question, docs, llm):
        if "refund" in question:
            return {"answer": "Refunds are on page two.", "source_pages": [2]}
        return {
            "answer": "I could not find this information in the uploaded PDF.",
            "source_pages": [3],
        }

    monkeypatch.setattr(evaluation, "retrieve_relevant_chunks", fake_retrieve_relevant_chunks)
    monkeypatch.setattr(evaluation, "answer_question", fake_answer_question)
    monkeypatch.setattr(evaluation, "get_llm", lambda settings: object())

    report = evaluation.run_basic_evaluation("pdf_docs", "doc-123", str(qa_file))

    assert report["metrics"]["retrieval_hit_rate"] == 0.5
    assert report["metrics"]["not_found_rate"] == 0.5
    assert report["rows"][0]["retrieval_hit"] is True
    assert report["rows"][1]["retrieval_hit"] is False
    assert report["most_wrong_examples"] == [report["rows"][1]]

    with output_file.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["question"] == "Where is the refund policy?"
    assert rows[0]["expected_pages"] == "[2]"
    assert rows[1]["retrieval_hit"] == "False"


def test_docs_from_retrieved_chunks_tolerates_non_dict_metadata():
    # A retrieved chunk can carry a non-dict metadata value (a stray
    # string from a JSON retriever, for example); dict() on it used to
    # raise ValueError/TypeError and lose the whole eval run instead
    # of building the doc with empty metadata.
    from src.evaluation import _docs_from_retrieved_chunks

    docs = _docs_from_retrieved_chunks(
        [
            {"text": "chunk text", "page_number": 2, "metadata": "page 2"},
            {"text": "other text", "page_number": 3, "metadata": 123},
        ]
    )

    assert docs[0].page_content == "chunk text"
    assert docs[0].metadata == {"page_number": 2, "page": 2}
    assert docs[1].metadata == {"page_number": 3, "page": 3}


def test_write_csv_failure_leaves_previous_file_intact(tmp_path, monkeypatch):
    # A crash or failed write mid-CSV used to leave a partial
    # eval_results.csv, and the next read saw truncated rows with no
    # sign the run had failed; the write is atomic now, so a failure
    # must leave the previous file untouched and no temp file behind.
    from src.evaluation import _write_csv

    output_file = tmp_path / "eval_results.csv"
    previous = "question,generated_answer\nold question,old answer\n"
    output_file.write_text(previous, encoding="utf-8")
    rows = [
        {
            "question": "q1",
            "generated_answer": "a1",
            "reference_answer": "r1",
            "expected_pages": [2],
            "retrieved_pages": [2],
            "retrieval_hit": True,
            "notes": "",
        },
        {
            "question": "q2",
            "generated_answer": "a2",
            "reference_answer": "r2",
            "expected_pages": [9],
            "retrieved_pages": [3],
            "retrieval_hit": False,
            "notes": "expected page not retrieved",
        },
    ]

    original_writerow = csv.DictWriter.writerow
    calls = {"n": 0}

    def failing_writerow(self, row):
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError("disk full")
        return original_writerow(self, row)

    monkeypatch.setattr(csv.DictWriter, "writerow", failing_writerow)

    with pytest.raises(OSError, match="disk full"):
        _write_csv(rows, output_file)

    assert output_file.read_text(encoding="utf-8") == previous
    assert list(tmp_path.glob(".eval-results-*.tmp")) == []


def test_run_basic_evaluation_reports_bad_qa_file_before_llm_setup(monkeypatch):
    # A missing QA file used to surface only after get_llm raised
    # (e.g. MissingApiKeyError with no Groq key), so the user fixed
    # credentials first and only then learned the file was bad; the
    # file is loaded first now, so its error wins.
    from src import evaluation

    def failing_get_llm(settings):
        raise RuntimeError("LLM client could not be built")

    monkeypatch.setattr(evaluation, "get_llm", failing_get_llm)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        evaluation.run_basic_evaluation("pdf_docs", "doc-123", "no-such-qa-file.jsonl")


def test_docs_from_retrieved_chunks_skips_non_dict_chunks():
    # A stray string/None chunk from a JSON retriever crashed on
    # chunk.get with a bare AttributeError and lost the whole eval
    # run; it has no text or page, so it is skipped and the real
    # chunks still build docs.
    from src.evaluation import _docs_from_retrieved_chunks

    docs = _docs_from_retrieved_chunks(
        ["stray", None, 123, {"text": "chunk text", "page_number": 2}]
    )

    assert len(docs) == 1
    assert docs[0].page_content == "chunk text"
    assert docs[0].metadata == {"page_number": 2, "page": 2}


def test_unique_ints_drops_huge_int_page():
    # float(10**400) raises OverflowError, not ValueError, so a huge
    # int page crashed _unique_ints and lost the whole eval run.
    from src.evaluation import _unique_ints

    assert _unique_ints([10**400, 3]) == [3]


def test_unique_ints_treats_bare_string_as_one_page():
    # Iterating the string "12" yielded pages 1 and 2, inventing a
    # retrieval hit for a single expected page 12.
    from src.evaluation import _unique_ints

    assert _unique_ints("12") == [12]
    assert _unique_ints(["12", 3]) == [3, 12]
    assert _unique_ints(b"\x01\x02") == []


def test_docs_from_retrieved_chunks_non_string_text_becomes_empty():
    from src.evaluation import _docs_from_retrieved_chunks

    docs = _docs_from_retrieved_chunks(
        [{"text": None, "page_number": 2}, {"text": 123, "page_number": 3}]
    )
    assert [d.page_content for d in docs] == ["", ""]


def test_unique_ints_treats_bare_number_as_one_page():
    # A result's source_pages can be the bare int 5 rather than [5]
    # (the loader accepts the same scalar shape for expected_pages);
    # a number is not iterable, so it crashed _unique_ints with a
    # bare TypeError and lost the whole eval run.
    from src.evaluation import _unique_ints

    assert _unique_ints(5) == [5]
    assert _unique_ints(5.0) == [5]
    assert _unique_ints(0) == [0]
    assert _unique_ints(True) == []
    assert _unique_ints(-3) == []
    assert _unique_ints(3.5) == []


def test_docs_from_retrieved_chunks_unset_metadata_page_does_not_shadow_chunk_page():
    # Explicit None page keys in metadata shadowed the chunk's real
    # page_number (setdefault only fills absent keys), so the eval
    # fallback found no retrieved page and scored a hit as a miss.
    from src.evaluation import _docs_from_retrieved_chunks

    docs = _docs_from_retrieved_chunks(
        [{"text": "hi", "page_number": 5, "metadata": {"page_number": None, "page": None}}]
    )
    assert docs[0].metadata == {"page_number": 5, "page": 5}

    # The reverse shape: no chunk page, one metadata key set — the
    # unset key is filled from the set one instead of staying None.
    docs = _docs_from_retrieved_chunks(
        [{"text": "hi", "page_number": None, "metadata": {"page": 7}}]
    )
    assert docs[0].metadata == {"page": 7, "page_number": 7}
