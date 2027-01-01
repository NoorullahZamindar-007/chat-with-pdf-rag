import pytest

from src.utils import ensure_directories, format_source_pages


def test_format_source_pages_single_page():
    assert format_source_pages([4]) == "page 4"


def test_format_source_pages_multiple_pages():
    assert format_source_pages([2, 4, 7]) == "pages 2, 4, 7"


def test_format_source_pages_empty():
    assert format_source_pages([]) == "No source pages"


def test_format_source_pages_sorts_and_dedupes():
    # Retrieval yields pages in relevance order with one entry per chunk.
    assert format_source_pages([7, 2, 7, 4]) == "pages 2, 4, 7"
    assert format_source_pages([3, 3]) == "page 3"


def test_format_source_pages_drops_non_int_entries():
    # A None or non-int page (from a JSON retriever) used to crash
    # sorted() with TypeError; it is dropped instead.
    assert format_source_pages([3, None, 2, "x", True]) == "pages 2, 3"
    assert format_source_pages([None]) == "No source pages"


def test_ensure_directories_creates_nested_paths(tmp_path):
    target = tmp_path / "a" / "b" / "uploads"

    ensure_directories(target)

    assert target.is_dir()


def test_ensure_directories_accepts_multiple_paths(tmp_path):
    first = tmp_path / "one"
    second = tmp_path / "two" / "nested"

    ensure_directories(first, second)

    assert first.is_dir()
    assert second.is_dir()


def test_format_source_pages_drops_negative_pages():
    # The rest of the pipeline (_source_page, _display_page,
    # _unique_ints) already rejects negative values as not-a-page,
    # but this list kept them and cited "page -1" to the user.
    assert format_source_pages([3, -1, 2]) == "pages 2, 3"
    assert format_source_pages([-5]) == "No source pages"


def test_format_source_pages_rejects_none():
    # None entries inside the list are dropped, but a None list itself
    # used to crash set(None) with a bare TypeError.
    with pytest.raises(ValueError, match="pages must not be None"):
        format_source_pages(None)


def test_format_source_pages_drops_unhashable_entries():
    # A list/dict page entry crashed set(pages) with "unhashable type"
    # before the non-int filter could drop it.
    assert format_source_pages([3, [2], {"page": 4}, 2]) == "pages 2, 3"
    assert format_source_pages([[1]]) == "No source pages"


def test_format_source_pages_bare_int_is_one_page():
    # A bare numeric source_pages (4, not [4]) crashed with a bare
    # TypeError; the eval loader treats it as one page, so do here.
    assert format_source_pages(4) == "page 4"
    assert format_source_pages(-1) == "No source pages"
    with pytest.raises(ValueError, match="list of page numbers"):
        format_source_pages("12")


def test_format_source_pages_integral_float_pages():
    # 3.0 (a JSON retriever's page) is kept by _unique_ints/_source_page
    # but was dropped here, and the bare shapes crashed outright:
    # format_source_pages(4.0) and format_source_pages(True) raised a
    # bare TypeError ("'float'/'bool' object is not iterable").
    assert format_source_pages([3.0, 4]) == "pages 3, 4"
    assert format_source_pages(4.0) == "page 4"
    assert format_source_pages(True) == "No source pages"
    # Non-integral / non-finite floats are still not pages.
    assert format_source_pages([3.5, float("nan"), float("inf"), 2]) == "page 2"
    # A huge int must not overflow the float finiteness check.
    assert format_source_pages([10**400, 3]) == f"pages 3, {10**400}"
