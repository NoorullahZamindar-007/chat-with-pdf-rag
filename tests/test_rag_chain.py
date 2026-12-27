from types import SimpleNamespace

import pytest

from src.rag_chain import (
    FALLBACK_ANSWER,
    answer_question,
    build_context,
    build_prompt,
    format_final_answer,
)


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=self.text)


def doc(text, page):
    return SimpleNamespace(page_content=text, metadata={"page": page})


def test_build_context_includes_page_numbers():
    context = build_context([doc("Refunds take 30 days.", 2)])

    assert "[Page 2]" in context
    assert "Refunds take 30 days." in context


def test_build_context_and_final_answer_reject_none_documents():
    # A None documents list used to crash the loop/comprehension with
    # a bare TypeError; fail fast like chunk_pages does for None pages.
    with pytest.raises(ValueError, match="documents must not be None"):
        build_context(None)
    with pytest.raises(ValueError, match="documents must not be None"):
        format_final_answer("Some answer", None)


def test_build_prompt_rejects_blank_question():
    # A blank question used to reach the LLM as "Question: " (or
    # "Question: None") and bill a call that cannot be answered;
    # answer_question already rejects it, so the prompt builder does
    # too, for direct callers.
    for blank in ("", "   ", None, 123):
        with pytest.raises(ValueError, match="The question must not be empty"):
            build_prompt(blank, [doc("Refunds take 30 days.", 2)])


def test_build_context_and_final_answer_tolerate_none_metadata():
    chunk = SimpleNamespace(page_content="Refunds take 30 days.", metadata=None)

    assert "[Page unknown]" in build_context([chunk])
    assert format_final_answer("Some answer", [chunk]) == {
        "answer": "Some answer",
        "source_pages": [],
    }


def test_build_context_and_final_answer_tolerate_plain_dict_chunks():
    # A plain-dict chunk (from a JSON retriever) used to be skipped as
    # empty: getattr(doc, "page_content") on a dict returns "", so the
    # chunk never reached the LLM and its page never reached source_pages.
    chunk = {"page_content": "Refunds take 30 days.", "metadata": {"page_number": 3}}

    assert "[Page 3]" in build_context([chunk])
    assert "Refunds take 30 days." in build_context([chunk])
    assert format_final_answer("Some answer", [chunk]) == {
        "answer": "Some answer",
        "source_pages": [3],
    }


def test_build_context_unset_page_content_does_not_shadow_real_text():
    # A JSON retriever can serialise both keys with one unset:
    # page_content=None (or blank, or a stray number) beside a real
    # text used to drop the chunk from the prompt entirely, because
    # dict.get/getattr only fall back when the key is absent — the
    # same shadowing _doc_page already guards for page/page_number.
    for unset in (None, "", "   ", 123):
        chunk = {
            "page_content": unset,
            "text": "Refunds take 30 days.",
            "metadata": {"page_number": 3},
        }
        assert "Refunds take 30 days." in build_context([chunk])
        assert format_final_answer("Some answer", [chunk])["source_pages"] == [3]

    object_chunk = SimpleNamespace(
        page_content=None, text="Refunds take 30 days.", metadata={"page": 2}
    )
    assert "[Page 2]" in build_context([object_chunk])

    # A real page_content still wins when both keys carry text.
    both = {"page_content": "primary", "text": "secondary", "metadata": {"page": 1}}
    assert "primary" in build_context([both])
    assert "secondary" not in build_context([both])


def test_build_context_tolerates_dict_chunk_with_text_key_and_bad_metadata():
    chunk = {"text": "Refunds take 30 days.", "metadata": "not-a-dict"}

    assert "[Page unknown]" in build_context([chunk])
    assert "Refunds take 30 days." in build_context([chunk])
    assert format_final_answer("Some answer", [chunk]) == {
        "answer": "Some answer",
        "source_pages": [],
    }


def test_build_context_skips_empty_text_chunks():
    # An empty-text chunk used to add a bare "[Page 3]" block with no
    # content, which the LLM could read as a cited source.
    context = build_context([doc("", 3), doc("Refunds take 30 days.", 2)])

    assert "[Page 3]" not in context
    assert "[Page 2]" in context
    assert "Refunds take 30 days." in context
    assert build_context([doc("", 3)]) == ""


def test_build_context_renders_pages_like_source_pages():
    # The context label and source_pages must agree: a retriever may
    # hand back 3.0 or "3", both page 3, while 3.5 and "abc" are not
    # pages at all — the old label rendered them verbatim as
    # "[Page 3.0]" and "[Page abc]".
    context = build_context(
        [doc("A", 3.0), doc("B", "3"), doc("C", 3.5), doc("D", "abc")]
    )

    assert "[Page 3]" in context
    assert "[Page 3.0]" not in context
    assert "[Page 3.5]" not in context
    assert "[Page abc]" not in context
    assert context.count("[Page unknown]") == 2


def test_build_prompt_keeps_question_and_pdf_context():
    prompt = build_prompt("What is the refund period?", [doc("Refunds take 30 days.", 2)])

    assert "Do not use outside knowledge" in prompt
    assert "PDF context:" in prompt
    assert "Question: What is the refund period?" in prompt
    assert "Refunds take 30 days." in prompt


def test_answer_question_rejects_blank_question():
    llm = FakeLLM("ignored")
    documents = [doc("Refunds take 30 days.", 2)]
    for blank in ("", "   ", "\n\t "):
        with pytest.raises(ValueError, match="empty"):
            answer_question(blank, documents, llm)

    assert llm.messages is None


def test_answer_question_rejects_non_string_question():
    llm = FakeLLM("ignored")
    documents = [doc("Refunds take 30 days.", 2)]

    # A non-string question is truthy, so it used to pass the blank
    # check and crash on .strip() with a bare AttributeError.
    with pytest.raises(ValueError, match="empty"):
        answer_question(123, documents, llm)

    assert llm.messages is None


def test_answer_question_rejects_none_llm():
    documents = [doc("Refunds take 30 days.", 2)]

    # A missing LLM used to fail deep in the call as a bare
    # AttributeError ("'NoneType' object has no attribute 'invoke'").
    with pytest.raises(ValueError, match="llm must not be None"):
        answer_question("What is the refund period?", documents, None)


def test_answer_question_without_context_returns_fallback():
    result = answer_question("What is the policy?", [], FakeLLM("ignored"))

    assert result["answer"] == FALLBACK_ANSWER
    assert result["source_pages"] == []


def test_format_final_answer_adds_unique_sorted_source_pages():
    final = format_final_answer(
        "The refund period is 30 days.",
        [doc("A", 4), doc("B", 2), doc("C", 4)],
    )

    assert final["answer"] == "The refund period is 30 days."
    assert final["source_pages"] == [2, 4]


def test_format_final_answer_keeps_integral_float_and_string_pages():
    # A retriever may hand back 3.0 or "3"; both are page 3, and a
    # cited chunk used to vanish from source_pages in that case.
    # Non-integral floats and negative values are still not pages.
    final = format_final_answer(
        "Answer.",
        [doc("A", 3.0), doc("B", "3"), doc("C", 3.5), doc("D", -1)],
    )

    assert final["source_pages"] == [3]


def test_answer_question_passes_prompt_to_llm_and_keeps_sources():
    llm = FakeLLM("The refund period is 30 days.")

    result = answer_question("What is the refund period?", [doc("Refunds take 30 days.", 2)], llm)

    assert result["answer"] == "The refund period is 30 days."
    assert result["source_pages"] == [2]
    assert "Question: What is the refund period?" in llm.messages[-1].content


def test_answer_question_falls_back_when_llm_content_is_none():
    # An LLM wrapper may return content=None for an empty response;
    # that used to crash _response_text on .strip() instead of
    # returning the fallback answer like an empty reply does.
    llm = FakeLLM(None)

    result = answer_question("What is the refund period?", [doc("Refunds take 30 days.", 2)], llm)

    assert result == {"answer": FALLBACK_ANSWER, "source_pages": []}


def test_fallback_answer_carries_no_source_pages():
    # When the LLM itself replies with the fallback text, the UI
    # used to show "Page 2 / Page 5" pills under an answer saying
    # the information could not be found.
    llm = FakeLLM(FALLBACK_ANSWER)
    docs = [doc("Refunds take 30 days.", 2), doc("Shipping is free.", 5)]

    result = answer_question("What is the warranty?", docs, llm)

    assert result == {"answer": FALLBACK_ANSWER, "source_pages": []}


def test_format_final_answer_tolerates_non_string_answer():
    # A None or non-string answer used to crash on .strip() with a bare
    # AttributeError and lose the whole turn; coerce it like
    # _response_text does, so only a genuinely empty answer falls back.
    assert format_final_answer(None, []) == {
        "answer": FALLBACK_ANSWER,
        "source_pages": [],
    }
    assert format_final_answer(42, []) == {
        "answer": "42",
        "source_pages": [],
    }
    assert format_final_answer("  ", []) == {
        "answer": FALLBACK_ANSWER,
        "source_pages": [],
    }


def test_answer_question_accepts_a_generator_of_documents():
    # A generator was exhausted building the prompt, so the answer
    # came back with source_pages=[] even though the prompt cited
    # page 2.
    llm = FakeLLM("The refund period is 30 days.")
    documents = (doc("Refunds take 30 days.", 2) for _ in range(1))

    result = answer_question("What is the refund period?", documents, llm)

    assert result["source_pages"] == [2]
    assert "[Page 2]" in llm.messages[-1].content


def test_answer_question_without_usable_text_returns_fallback_without_calling_llm():
    # Whitespace-only chunks used to reach the LLM as a bare
    # "[Page 3]" block and bill a call that could not be answered
    # from the context; they are no context, like an empty list.
    llm = FakeLLM("ignored")

    result = answer_question(
        "What is the policy?", [doc("  \n ", 3), doc("", 4)], llm
    )

    assert result == {"answer": FALLBACK_ANSWER, "source_pages": []}
    assert llm.messages is None
    assert build_context([doc("  \n ", 3)]) == ""


def test_huge_int_page_is_not_a_page():
    # float(10**400) raises OverflowError, not ValueError, so a huge
    # int page from a JSON retriever crashed citation rendering
    # instead of citing as unknown / dropping from source_pages.
    huge = 10**400
    assert "[Page unknown]" in build_context([doc("A", huge)])
    assert format_final_answer("Answer.", [doc("A", huge)])["source_pages"] == []


def test_non_string_chunk_text_is_not_prompted_or_cited():
    # A non-string text (an int page number passed as text by a JSON
    # retriever) is truthy, so it passed the empty check and was
    # rendered into the prompt as a bare "123" block, cited its page,
    # and billed an LLM call when it was the only chunk. The chunker
    # and vector store already treat it as no text.
    assert build_context([doc(123, 3)]) == ""
    assert build_context([{"text": 123, "metadata": {"page": 3}}]) == ""
    assert format_final_answer(
        "Answer.", [doc(123, 3), doc("Refunds take 30 days.", 2)]
    ) == {"answer": "Answer.", "source_pages": [2]}

    llm = FakeLLM("ignored")
    result = answer_question("What is the policy?", [doc(123, 3)], llm)
    assert result == {"answer": FALLBACK_ANSWER, "source_pages": []}
    assert llm.messages is None


def test_unset_page_does_not_shadow_page_number():
    # dict.get("page", ...) only falls back when the key is absent, so
    # metadata {"page": None, "page_number": 3} (one path writes
    # "page", the other "page_number", a JSON retriever serialises the
    # unset one as None) cited as "[Page unknown]" and dropped the
    # chunk from source_pages even though its real page was present.
    for bad_page in (None, "", "abc", 3.5, -1):
        chunk = SimpleNamespace(
            page_content="Refunds take 30 days.",
            metadata={"page": bad_page, "page_number": 3},
        )
        assert "[Page 3]" in build_context([chunk])
        assert format_final_answer("Answer.", [chunk])["source_pages"] == [3]
    # A valid "page" still wins when both keys carry a page.
    chunk = SimpleNamespace(
        page_content="Refunds take 30 days.",
        metadata={"page": 2, "page_number": 3},
    )
    assert "[Page 2]" in build_context([chunk])
    assert format_final_answer("Answer.", [chunk])["source_pages"] == [2]
