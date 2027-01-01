import csv
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.config import BASE_DIR, get_settings
from src.llm import get_llm
from src.retriever import retrieve_relevant_chunks

try:   
    from src.rag_chain import answer_question
except Exception: 
    answer_question = None 
  
EVAL_RESULTS_FILE = BASE_DIR / "data" / "eval" / "eval_results.csv"   
NOT_FOUND_TEXT = "I could not find this information in the uploaded PDF."

def _load_qa_file(qa_file: str) -> list[dict[str, Any]]:
    path = Path(qa_file)
    if not path.exists(): 
        raise FileNotFoundError(f"Evaluation QA file does not exist: {qa_file}")

    examples: list[dict[str, Any]] = []
    # utf-8-sig strips a leading BOM: QA files saved by Excel/Windows
    # editors often start with one, and plain utf-8 leaves \ufeff on
    # line 1 so json.loads fails with "Invalid JSON on line 1".
    # A directory (or an unreadable file) passes the exists check and
    # then escaped path.open as a raw OSError; report it as a problem
    # with the QA file itself, naming the path, like the missing-file
    # error above.
    try:
        file = path.open("r", encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"Could not read evaluation QA file: {qa_file}") from exc
    with file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                # A bare JSONDecodeError names the column but not which
                # line of the QA file broke, so a bad line in a long
                # file was painful to locate.
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            # A valid JSON line need not be an object: a string line
            # containing "question" passed the membership check below
            # (substring test) and then crashed on setdefault with an
            # AttributeError, and a number line crashed with TypeError.
            if not isinstance(item, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}.")
            if "question" not in item or "reference_answer" not in item:
                raise ValueError(f"Missing question/reference_answer on line {line_number}.")
            # A numeric question/reference_answer passes the presence
            # check above but crashes later (question.strip() in the
            # retriever); reject it here with the line number instead
            # of letting the whole eval run die on a confusing error.
            for field in ("question", "reference_answer"):
                if not isinstance(item[field], str):
                    raise ValueError(
                        f"Expected {field} to be a string on line {line_number}."
                    )
                # A blank string passes the type check but dies later
                # inside retrieve_relevant_chunks ("question must not
                # be blank") — after the LLM client was built and
                # earlier rows already processed. Reject it here with
                # the line number instead.
                if not item[field].strip():
                    raise ValueError(
                        f"Expected {field} to be non-blank on line {line_number}."
                    )
            # A single page number instead of a list is a natural
            # authoring mistake; treat it as a one-page list rather
            # than crashing the whole eval run in _unique_ints.
            expected_pages = item.setdefault("expected_pages", [])
            if isinstance(expected_pages, (int, float, str)) and not isinstance(
                expected_pages, bool
            ):
                item["expected_pages"] = [expected_pages]
            elif not isinstance(expected_pages, list):
                raise ValueError(
                    f"Expected expected_pages to be a list on line {line_number}."
                )
            examples.append(item)
    if not examples:
        # A file of only blank lines otherwise "passes" the eval with
        # all-zero metrics and a header-only CSV — a vacuous run that
        # looks successful. Fail loudly instead.
        raise ValueError(f"Evaluation QA file contains no examples: {path}")
    return examples


def _docs_from_retrieved_chunks(chunks: list[dict]) -> list[Any]:
    docs = []
    for chunk in chunks:
        # A non-dict chunk (a stray string/None from a JSON retriever)
        # crashed on chunk.get with a bare AttributeError and lost the
        # whole eval run; it carries no text or page to contribute, so
        # skip it — the same tolerance applied to non-dict metadata
        # below.
        if not isinstance(chunk, dict):
            continue
        page = chunk.get("page_number")
        # A retrieved chunk can carry a non-dict metadata value (a
        # stray string from a JSON retriever, for example); dict() on
        # it raises ValueError/TypeError and loses the whole eval run,
        # so treat it as no metadata instead — the same tolerance the
        # retriever already applies before these chunks are built.
        raw_metadata = chunk.get("metadata") or {}
        metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
        # An explicit None/blank page key (a JSON retriever serialising
        # an unset field) shadowed the chunk's real page_number:
        # setdefault only fills an absent key, so metadata stayed
        # {"page_number": None, "page": None} beside page_number=5 and
        # the eval fallback found no retrieved page, scoring a real
        # retrieval hit as a miss. Fill unset keys from the first
        # candidate that actually parses as a page (chunk first, then
        # either metadata key); valid differing values are left alone.
        fallback = next(
            (
                candidate
                for candidate in (page, metadata.get("page_number"), metadata.get("page"))
                if _unique_ints([candidate])
            ),
            None,
        )
        for key in ("page_number", "page"):
            current = metadata.get(key)
            if current is None or (isinstance(current, str) and not current.strip()):
                metadata[key] = fallback if fallback is not None else page
        # A non-string text (None/123 from a JSON retriever) built a doc
        # whose page_content crashed the prompt builder / metrics on
        # .split()/.lower(); it carries no usable text, so store "".
        text = chunk.get("text", "")
        docs.append(
            SimpleNamespace(
                page_content=text if isinstance(text, str) else "", metadata=metadata
            )
        )
    return docs


def _unique_ints(values) -> list[int]:
    """Collect distinct page numbers, keeping only integral values.

    The old int(value) silently truncated non-integral floats (3.5
    became page 3, inventing a retrieval hit) and counted booleans
    (True became page 1). Only real page numbers survive now.
    """
    # A bare string is one page value, not an iterable of pages:
    # iterating "12" yielded pages 1 and 2, inventing a retrieval hit
    # for a QA row whose expected_pages was the single page 12 (the
    # loader wraps a scalar expected_pages, so "12" arrives as ["12"]
    # there, but a result's source_pages can be the bare string).
    # Bytes are the same trap (b"\x01\x02" iterated to pages 1, 2);
    # float() rejects them below, so they drop like other non-pages.
    # A bare number is the same single-page shape (a result's
    # source_pages can be the int 5, not [5], just as the loader
    # accepts a scalar expected_pages): it is not iterable, so it
    # crashed the loop below with a bare TypeError and lost the
    # whole eval run. A bool wraps too and drops in the loop.
    if isinstance(values, (str, bytes, int, float)):
        values = [values]
    pages = []
    for value in values or []:
        if isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            # float(10**400) raises OverflowError: a huge int page is
            # not a page, and must not lose the whole eval run.
            continue
        if number != number or number in (float("inf"), float("-inf")):
            continue
        if int(number) != number or number < 0:
            continue
        pages.append(int(number))
    return sorted(set(pages))


def _notes(retrieval_hit: bool, not_found: bool, expected_pages: list[int], retrieved_pages: list[int]) -> str:
    notes = []
    irrelevant_pages = sorted(set(retrieved_pages) - set(expected_pages))
    if not retrieval_hit:
        notes.append("expected page not retrieved")
    if not_found:
        notes.append("answer says not found")
    if len(irrelevant_pages) >= 3:
        notes.append("too many irrelevant source pages")
    return "; ".join(notes)


def _write_csv(rows: list[dict], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question",
        "generated_answer",
        "reference_answer",
        "expected_pages",
        "retrieved_pages",
        "retrieval_hit",
        "notes",
    ]
    # Write to a temp file in the same directory and rename it into
    # place: a crash or failed write mid-CSV used to leave a partial
    # eval_results.csv, and the next read saw truncated rows with no
    # sign the run had failed. os.replace is atomic on the same
    # filesystem, and the temp file is removed if anything fails so
    # no junk accumulates.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_file.parent,
            prefix=".eval-results-",
            suffix=".tmp",
            mode="w",
            newline="",
            encoding="utf-8",
            delete=False,
        ) as file:
            tmp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        **row,
                        "expected_pages": json.dumps(row["expected_pages"]),
                        "retrieved_pages": json.dumps(row["retrieved_pages"]),
                    }
                )
        os.replace(tmp_path, output_file)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _metrics(rows: list[dict]) -> dict[str, float]:
    total = len(rows) or 1
    answer_lengths = [len(row["generated_answer"].split()) for row in rows]
    source_counts = [len(row["retrieved_pages"]) for row in rows]
    return {
        "retrieval_hit_rate": sum(row["retrieval_hit"] for row in rows) / total,
        "average_answer_length": sum(answer_lengths) / total,
        "not_found_rate": sum(NOT_FOUND_TEXT.lower() in row["generated_answer"].lower() for row in rows) / total,
        "average_number_of_source_pages": sum(source_counts) / total,
    }


def run_basic_evaluation(collection_name: str, document_id: str, qa_file: str) -> dict[str, Any]:
    """Run a simple RAG evaluation and save row-level error analysis to CSV."""
    global answer_question
    if answer_question is None:
        try:
            from src.rag_chain import answer_question as imported_answer_question
        except Exception as exc:
            raise RuntimeError("Evaluation needs rag_chain dependencies installed.") from exc
        answer_question = imported_answer_question

    # Load the QA file before building the LLM client: a missing or
    # malformed file used to surface only after get_llm raised (e.g.
    # MissingApiKeyError with no Groq key), so the user fixed
    # credentials first and only then learned the file was bad.
    examples = _load_qa_file(qa_file)
    settings = get_settings()
    llm = get_llm(settings)
    rows: list[dict] = []

    for item in examples:
        expected_pages = _unique_ints(item.get("expected_pages", []))
        retrieved = retrieve_relevant_chunks(
            item["question"],
            collection_name,
            document_id,
            top_k=settings.top_k,
        )
        docs = _docs_from_retrieved_chunks(retrieved)
        result = answer_question(item["question"], docs, llm)
        retrieved_pages = _unique_ints(
            result.get("source_pages") if isinstance(result, dict) else None
        ) or _unique_ints(
            doc.metadata.get("page") for doc in docs
        )
        retrieval_hit = bool(set(expected_pages) & set(retrieved_pages))
        # A non-string answer (None from a failed LLM call serialised
        # through JSON) crashed here on .lower() and again in _metrics
        # on .split(), losing the whole eval run after retrieval had
        # already succeeded; treat it as the empty answer it is.
        raw_answer = result.get("answer", "") if isinstance(result, dict) else ""
        generated_answer = raw_answer if isinstance(raw_answer, str) else ""
        not_found = NOT_FOUND_TEXT.lower() in generated_answer.lower()
        notes = _notes(retrieval_hit, not_found, expected_pages, retrieved_pages)

        rows.append(
            {
                "question": item["question"],
                "generated_answer": generated_answer,
                "reference_answer": item["reference_answer"],
                "expected_pages": expected_pages,
                "retrieved_pages": retrieved_pages,
                "retrieval_hit": retrieval_hit,
                "notes": notes,
            }
        )

    _write_csv(rows, EVAL_RESULTS_FILE)
    most_wrong_examples = [row for row in rows if row["notes"]]
    return {
        "metrics": _metrics(rows),
        "rows": rows,
        "most_wrong_examples": most_wrong_examples,
        "output_file": str(EVAL_RESULTS_FILE),
    }
