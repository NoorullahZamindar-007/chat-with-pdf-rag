import importlib.util

import pytest

from src.pdf_loader import extract_pdf_pages, save_uploaded_pdf, validate_pdf
from src.text_cleaner import clean_text
from src.utils import generate_document_id


def test_validate_pdf_rejects_renamed_non_pdf_on_disk(tmp_path):
    """A renamed non-PDF saved to disk must fail even though its name ends in .pdf.

    The upload-time magic-byte peek is skipped for raw streams, so this
    saved-file check is the last clear checkpoint before extraction.
    """
    file_path = tmp_path / "fake.pdf"
    file_path.write_bytes(b"MZ\x90\x00not a pdf")

    with pytest.raises(ValueError, match="does not look like a PDF"):
        validate_pdf(str(file_path), max_size_mb=10)


def test_validate_pdf_accepts_real_pdf_magic_bytes(tmp_path):
    """A file starting with %PDF- passes the magic-byte check."""
    file_path = tmp_path / "real.pdf"
    file_path.write_bytes(b"%PDF-1.7\n%fake content")

    validate_pdf(str(file_path), max_size_mb=10)  # must not raise


def test_validate_pdf_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_pdf(str(tmp_path / "missing.pdf"), max_size_mb=1)


def test_validate_pdf_rejects_non_pdf_file(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("not a pdf")

    with pytest.raises(ValueError, match="PDF"):
        validate_pdf(str(file_path), max_size_mb=1)


def test_validate_pdf_rejects_a_directory_named_like_a_pdf(tmp_path):
    """A directory named x.pdf is not a PDF file.

    It exists and has the right suffix, so it used to fall through to
    the magic-byte read and escape as a raw IsADirectoryError instead
    of a clear validation error.
    """
    dir_path = tmp_path / "folder.pdf"
    dir_path.mkdir()

    with pytest.raises(ValueError, match="not a readable file"):
        validate_pdf(str(dir_path), max_size_mb=10)


def test_validate_pdf_rejects_an_unreadable_pdf(tmp_path, monkeypatch):
    """A file that cannot be read must fail validation clearly.

    The magic-byte read used to leak the raw OSError (e.g. a permission
    error) instead of a ValueError the app can report as a bad upload.
    """
    from pathlib import Path

    file_path = tmp_path / "locked.pdf"
    file_path.write_bytes(b"%PDF-1.7\n%fake content")

    def _blocked_open(self, *args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr(Path, "open", _blocked_open)

    with pytest.raises(ValueError, match="Could not read this PDF file"):
        validate_pdf(str(file_path), max_size_mb=10)


def test_validate_pdf_rejects_large_file(tmp_path):
    file_path = tmp_path / "large.pdf"
    file_path.write_bytes(b"0" * 2)

    with pytest.raises(ValueError, match="too large"):
        validate_pdf(str(file_path), max_size_mb=0)


def test_generate_document_id_uses_file_hash(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"same content")

    assert generate_document_id(str(file_path)) == generate_document_id(str(file_path))


class _FakeUpload:
    """Minimal stand-in for Streamlit's UploadedFile (getvalue only)."""

    def __init__(self, data: bytes):
        self._data = data

    def getvalue(self):
        return self._data


def test_save_uploaded_pdf_reports_whether_it_created_the_file(tmp_path):
    # Content-addressed saves reuse the same path for identical PDFs;
    # callers need to know if this call created the file, so a failed
    # re-index does not delete a copy an earlier index still references.
    first_path, first_hash, first_created = save_uploaded_pdf(
        _FakeUpload(b"%PDF-1.7 fake"), tmp_path
    )
    second_path, second_hash, second_created = save_uploaded_pdf(
        _FakeUpload(b"%PDF-1.7 fake"), tmp_path
    )

    assert first_created is True
    assert second_created is False
    assert first_path == second_path
    assert first_hash == second_hash
    assert first_path.read_bytes() == b"%PDF-1.7 fake"


def test_save_uploaded_pdf_leaves_no_partial_file_when_the_rename_fails(tmp_path, monkeypatch):
    # A failed write used to leave a partial file at the hash path,
    # which every later upload of the same PDF reused as if complete.
    # The save must be all-or-nothing: no target file and no temp file.
    from src import pdf_loader

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(pdf_loader.os, "replace", failing_replace)

    with pytest.raises(OSError, match="disk full"):
        save_uploaded_pdf(_FakeUpload(b"%PDF-1.7 fake"), tmp_path)

    assert list(tmp_path.iterdir()) == []

def test_clean_text_normalizes_noise_without_removing_punctuation():
    messy = " Hello,\x00   world! \n\n\n This   stays: yes? "

    assert clean_text(messy) == "Hello, world!\n\nThis stays: yes?"


@pytest.mark.skipif(
    importlib.util.find_spec("pymupdf") is None
    and importlib.util.find_spec("fitz") is None,
    reason="PyMuPDF not installed",
)
def test_extract_pdf_pages_reads_text_and_metadata(tmp_path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello from page one")
    doc.save(pdf_path)
    doc.close()

    pages = extract_pdf_pages(str(pdf_path), document_id="doc-123")

    assert len(pages) == 1
    assert pages[0].document_id == "doc-123"
    assert pages[0].file_name == "sample.pdf"
    assert pages[0].page_number == 1
    assert "Hello from page one" in pages[0].text
    assert pages[0].metadata == {
        "document_id": "doc-123",
        "file_name": "sample.pdf",
        "page_number": 1,
        "extraction_method": "pymupdf",
    }


@pytest.mark.skipif(
    importlib.util.find_spec("pymupdf") is None
    and importlib.util.find_spec("fitz") is None,
    reason="PyMuPDF not installed",
)
def test_extract_pdf_pages_rejects_scanned_or_empty_pdf(tmp_path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    pdf_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    with pytest.raises(ValueError, match="OCR"):
        extract_pdf_pages(str(pdf_path), document_id="doc-123")


def test_extract_pdf_pages_rejects_password_protected_pdf(monkeypatch):
    """A locked PDF must fail with a clear message, not the OCR hint."""
    import src.pdf_loader as pdf_loader

    class FakeDoc:
        needs_pass = True
        page_count = 1

        def close(self):
            pass

    class FakeFitz:
        @staticmethod
        def open(path):
            return FakeDoc()

    monkeypatch.setattr(pdf_loader, "fitz", FakeFitz())
    with pytest.raises(ValueError, match="password-protected"):
        pdf_loader.extract_pdf_pages("locked.pdf", document_id="doc-123")


def test_extract_pdf_pages_skips_unreadable_page(monkeypatch):
    """One malformed page must not abort extraction of the other pages."""
    import src.pdf_loader as pdf_loader

    class FakePage:
        def __init__(self, text=None, broken=False):
            self._text = text
            self._broken = broken

        def get_text(self, kind):
            if self._broken:
                raise RuntimeError("broken content stream")
            return self._text

    class FakeDoc:
        needs_pass = False
        page_count = 3

        def __iter__(self):
            return iter(
                [FakePage("first page"), FakePage(broken=True), FakePage("third page")]
            )

        def close(self):
            pass

    class FakeFitz:
        @staticmethod
        def open(path):
            return FakeDoc()

    monkeypatch.setattr(pdf_loader, "fitz", FakeFitz())
    pages = pdf_loader.extract_pdf_pages("sample.pdf", document_id="doc-123")

    assert [page.page_number for page in pages] == [1, 3]
    assert "first page" in pages[0].text
    assert "third page" in pages[1].text


def test_extract_pdf_pages_fails_when_every_page_is_unreadable(monkeypatch):
    """If no page yields text, the existing empty-PDF error still fires."""
    import src.pdf_loader as pdf_loader

    class FakePage:
        def get_text(self, kind):
            raise RuntimeError("broken content stream")

    class FakeDoc:
        needs_pass = False
        page_count = 2

        def __iter__(self):
            return iter([FakePage(), FakePage()])

        def close(self):
            pass

    class FakeFitz:
        @staticmethod
        def open(path):
            return FakeDoc()

    monkeypatch.setattr(pdf_loader, "fitz", FakeFitz())
    with pytest.raises(ValueError, match="OCR"):
        pdf_loader.extract_pdf_pages("sample.pdf", document_id="doc-123")


def test_validate_pdf_upload_rejects_non_pdf_magic_bytes():
    """A renamed non-PDF fails validation even with a .pdf extension."""
    import src.pdf_loader as pdf_loader

    class FakeUpload:
        name = "evil.pdf"
        size = 4

        def getvalue(self):
            return b"MZ\x90\x00not a pdf"

    try:
        pdf_loader.validate_pdf_upload(FakeUpload(), max_size_mb=10)
    except pdf_loader.PDFValidationError as exc:
        assert "does not look like a PDF" in str(exc)
    else:
        raise AssertionError("expected PDFValidationError")

    class RealUpload:
        name = "real.pdf"
        size = 8

        def getvalue(self):
            return b"%PDF-1.7..."

    pdf_loader.validate_pdf_upload(RealUpload(), max_size_mb=10)  # must not raise


def test_extract_pdf_pages_reports_missing_file_cleanly(monkeypatch, tmp_path):
    """A missing path must fail as "Could not open", not FileNotFoundError.

    Hashing the file used to sit outside the open's try, so a missing
    path escaped generate_document_id as a raw FileNotFoundError.
    """
    import src.pdf_loader as pdf_loader

    class FakeFitz:
        @staticmethod
        def open(path):
            raise AssertionError("a missing file must fail before any open")

    monkeypatch.setattr(pdf_loader, "fitz", FakeFitz())
    with pytest.raises(ValueError, match="Could not open this PDF"):
        pdf_loader.extract_pdf_pages(str(tmp_path / "missing.pdf"))


def test_save_uploaded_pdf_repairs_a_corrupt_file_at_the_hash_path(tmp_path):
    # The save path is content-addressed: a truncated/corrupt leftover
    # there was reused as-is, so every re-upload of the same PDF
    # failed extraction as "corrupt" and could never repair itself.
    import hashlib

    data = b"%PDF-1.7 real content"
    pdf_path = tmp_path / f"{hashlib.sha256(data).hexdigest()}.pdf"
    pdf_path.write_bytes(b"junk")

    saved_path, _file_hash, created = save_uploaded_pdf(_FakeUpload(data), tmp_path)

    assert saved_path == pdf_path
    assert created is True
    assert pdf_path.read_bytes() == data

    # An exact match is still a reuse, not a rewrite.
    _path, _hash, created_again = save_uploaded_pdf(_FakeUpload(data), tmp_path)
    assert created_again is False


def test_validate_pdf_upload_rejects_non_string_name_and_bad_size():
    # A non-string name crashed .lower() with a bare AttributeError, a
    # string size crashed the limit comparison with a bare TypeError,
    # and a negative size passed both the empty and too-large checks.
    # All three are broken upload objects and must fail as the same
    # clear PDFValidationError other bad uploads get.
    import src.pdf_loader as pdf_loader

    class Upload:
        def __init__(self, name, size):
            self.name = name
            self.size = size

        def getvalue(self):
            return b"%PDF-1.7..."

    for bad in (Upload(123, 11), Upload(None, 11), Upload("x.pdf", "big"),
                Upload("x.pdf", -5), Upload("x.pdf", True)):
        with pytest.raises(pdf_loader.PDFValidationError):
            pdf_loader.validate_pdf_upload(bad, max_size_mb=10)

    pdf_loader.validate_pdf_upload(Upload("x.pdf", 11), max_size_mb=10)


def test_validate_pdf_rejects_bad_max_size_mb(tmp_path):
    # A string/None limit crashed the size comparison with a bare
    # TypeError, True silently meant 1 MB, inf disabled the check, and
    # a negative limit called every PDF "too large. Max size is -1 MB"
    # instead of naming the bad limit. Both validators reject them.
    import src.pdf_loader as pdf_loader

    file_path = tmp_path / "real.pdf"
    file_path.write_bytes(b"%PDF-1.7 content")

    class Upload:
        name = "real.pdf"
        size = 16

        def getvalue(self):
            return b"%PDF-1.7 content"

    for bad in ("25", None, True, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_size_mb must be"):
            validate_pdf(str(file_path), max_size_mb=bad)
        with pytest.raises(pdf_loader.PDFValidationError, match="max_size_mb must be"):
            pdf_loader.validate_pdf_upload(Upload(), max_size_mb=bad)

    validate_pdf(str(file_path), max_size_mb=10)
    pdf_loader.validate_pdf_upload(Upload(), max_size_mb=10)
