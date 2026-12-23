import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

try:
    # `import fitz` is deprecated (FutureWarning, removed in a future
    # PyMuPDF release); `pymupdf` is the supported import name. Fall
    # back to `fitz` for old PyMuPDF versions that lack the new name.
    import pymupdf as fitz  # PyMuPDF reads PDF pages and extracts selectable text.
except ImportError:
    try:
        import fitz
    except ImportError:  # Keeps validation helpers importable before dependencies are installed.
        fitz = None

from src.logger import get_logger
from src.text_cleaner import clean_text
from src.utils import generate_document_id

logger = get_logger(__name__)


class PDFValidationError(ValueError):
    """Raised when the uploaded file is not a usable PDF."""


@dataclass(frozen=True)
class PDFPage:
    """Small compatibility type used by the chunking tests and examples."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PageDocument:
    """One extracted PDF page plus metadata needed later in the RAG pipeline."""

    document_id: str
    file_name: str
    page_number: int
    text: str
    metadata: dict[str, Any]


def _max_pdf_bytes(max_size_mb, error: type[ValueError]) -> float:
    """Return the byte limit for max_size_mb, rejecting a bad limit.

    Config validates MAX_PDF_MB at startup, but a direct caller passing
    a string/None crashed the size comparison with a bare TypeError, a
    bool silently meant a 1 MB limit, an infinite limit disabled the
    check entirely, and a negative one reported every PDF as "too
    large. Max size is -1 MB" instead of naming the bad limit. Zero
    stays a valid (if useless) limit: everything is too large for it.
    """
    if (
        isinstance(max_size_mb, bool)
        or not isinstance(max_size_mb, (int, float))
        or (isinstance(max_size_mb, float) and not math.isfinite(max_size_mb))
        or max_size_mb < 0
    ):
        raise error(
            f"max_size_mb must be a non-negative number, got {max_size_mb!r}."
        )
    return max_size_mb * 1024 * 1024


def validate_pdf(file_path: str, max_size_mb: int) -> None:
    """Validate a PDF path before extraction."""
    max_bytes = _max_pdf_bytes(max_size_mb, ValueError)
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    # A directory named x.pdf exists and has the right suffix, so without
    # this it fell through to the magic-byte read and escaped as a raw
    # IsADirectoryError instead of a clear validation error.
    if not path.is_file():
        raise ValueError(f"PDF file is not a readable file: {file_path}")

    if path.stat().st_size > max_bytes:
        raise ValueError(f"PDF is too large. Max size is {max_size_mb} MB.")

    # Re-check magic bytes on the saved file itself. The upload-time peek is
    # skipped for raw streams (peeking would consume bytes the saver needs),
    # so a renamed non-PDF could otherwise reach extraction and fail there
    # with a misleading "file may be corrupt" message. An unreadable file
    # (permissions, a file that vanished mid-check) is a validation failure
    # too, not a raw OSError for the caller to decipher.
    try:
        with path.open("rb") as file:
            head = file.read(5)
    except OSError as exc:
        raise ValueError(f"Could not read this PDF file: {file_path}") from exc
    if not head.startswith(b"%PDF"):
        raise ValueError("The file does not look like a PDF.")


def validate_pdf_upload(uploaded_file, max_size_mb: int) -> None:
    """Validate Streamlit's UploadedFile before saving it."""
    if uploaded_file is None:
        raise PDFValidationError("Please upload a PDF file.")

    max_bytes = _max_pdf_bytes(max_size_mb, PDFValidationError)

    # A non-string name (an int/None from a hand-built upload object)
    # used to crash .lower() with a bare AttributeError instead of the
    # clear validation error every other bad upload gets.
    filename = getattr(uploaded_file, "name", "")
    if not isinstance(filename, str) or not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Only PDF files are supported.")

    size = getattr(uploaded_file, "size", None)
    if size is None and hasattr(uploaded_file, "getbuffer"):
        size = len(uploaded_file.getbuffer())

    # A negative size is neither 0 nor over the limit, so it used to
    # pass both checks below and validate an upload whose size is
    # meaningless; a string size crashed the limit comparison with a
    # bare TypeError. Streamlit always reports an int byte count, so
    # anything else is a broken upload object, not a usable PDF.
    if size is not None and (
        isinstance(size, bool) or not isinstance(size, int) or size < 0
    ):
        raise PDFValidationError("The uploaded PDF has an invalid size.")

    if size == 0:
        raise PDFValidationError("The uploaded PDF is empty.")

    if size and size > max_bytes:
        raise PDFValidationError(f"PDF is too large. Max size is {max_size_mb} MB.")

    # An extension check alone lets a renamed non-PDF through, which then
    # fails later with a confusing error. Peek at the magic bytes instead.
    # getvalue/getbuffer do not consume the stream, so the later save still
    # sees the full file; raw streams are skipped because peeking would
    # consume bytes the saver needs.
    head = None
    if hasattr(uploaded_file, "getvalue"):
        head = uploaded_file.getvalue()[:5]
    elif hasattr(uploaded_file, "getbuffer"):
        head = bytes(uploaded_file.getbuffer()[:5])
    # A getvalue() returning text instead of bytes made startswith
    # raise a bare TypeError; non-bytes content is not a PDF either.
    if head is not None and (
        not isinstance(head, (bytes, bytearray)) or not head.startswith(b"%PDF")
    ):
        raise PDFValidationError("The uploaded file does not look like a PDF.")


def _read_upload_bytes(uploaded_file: BinaryIO) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    if hasattr(uploaded_file, "getbuffer"):
        return bytes(uploaded_file.getbuffer())
    return uploaded_file.read()


def save_uploaded_pdf(uploaded_file, upload_dir: Path) -> tuple[Path, str, bool]:
    """Save a PDF using its SHA-256 hash so identical PDFs reuse the same path.

    Returns the path, the hash, and whether this call created the file:
    a failed re-index of an already-saved PDF must not delete the shared
    on-disk copy that an earlier successful index still references.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    data = _read_upload_bytes(uploaded_file)
    file_hash = hashlib.sha256(data).hexdigest()
    pdf_path = upload_dir / f"{file_hash}.pdf"
    # The path is content-addressed, so an existing file there should
    # hold exactly these bytes. A truncated/corrupt leftover (from a
    # pre-atomic-write save, or disk damage) was reused as-is forever:
    # every re-upload of the same PDF failed extraction as "corrupt"
    # and could never repair itself. Verify the bytes and rewrite
    # atomically when they differ; only an exact match is a reuse
    # (created=False, so a failed re-index keeps the shared copy).
    try:
        created = (
            not pdf_path.is_file()
            or pdf_path.stat().st_size != len(data)
            or pdf_path.read_bytes() != data
        )
    except OSError:
        created = True
    if created:
        # Write to a temp file in the same directory and rename it into
        # place: a crash or failed write mid-save used to leave a partial
        # file at the hash path, and every later upload of the same PDF
        # reused it (created=False) and failed extraction as "corrupt".
        # os.replace is atomic on the same filesystem, and the temp file
        # is removed if anything fails so no junk accumulates.
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=upload_dir, prefix=".upload-", suffix=".tmp", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
            os.replace(tmp_path, pdf_path)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
    return pdf_path, file_hash, created


def discard_saved_pdf(pdf_path: str | Path) -> None:
    """Delete a saved upload, e.g. when indexing failed and it is junk."""
    try:
        Path(pdf_path).unlink(missing_ok=True)
    except OSError:
        pass


def extract_pdf_pages(file_path: str, document_id: str | None = None) -> list[PageDocument]:
    """Extract cleaned text from each non-empty PDF page."""
    if fitz is None:
        raise RuntimeError("PyMuPDF is not installed. Run: pip install -r requirements.txt")

    path = Path(file_path)
    try:
        # Hashing the file used to sit outside this try, so a missing
        # path escaped generate_document_id as a raw FileNotFoundError
        # instead of the clean "Could not open" error below — the same
        # message a corrupt file gets, and the one the app reports.
        if document_id is None:
            document_id = generate_document_id(str(path))
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ValueError("Could not open this PDF. The file may be corrupt.") from exc

    pages: list[PageDocument] = []
    try:
        if getattr(doc, "needs_pass", False):
            raise ValueError(
                "This PDF is password-protected. "
                "Remove the password protection and upload it again."
            )

        if doc.page_count == 0:
            raise ValueError("The PDF is empty.")

        for page_index, page in enumerate(doc, start=1):
            # One malformed page (a broken content stream) must not
            # abort the whole PDF: skip it and keep the other pages.
            # The existing check below still fails when no page at all
            # yields text.
            try:
                text = clean_text(page.get_text("text"))
            except Exception:
                logger.warning(
                    "Skipping unreadable page %s in %s.",
                    page_index,
                    path.name,
                )
                continue
            # Empty pages are skipped, but a fully empty PDF fails below.
            if not text:
                continue

            metadata = {
                "document_id": document_id,
                "file_name": path.name,
                "page_number": page_index,
                "extraction_method": "pymupdf",
            }
            pages.append(
                PageDocument(
                    document_id=document_id,
                    file_name=path.name,
                    page_number=page_index,
                    text=text,
                    metadata=metadata,
                )
            )
    finally:
        doc.close()

    if not pages:
        raise ValueError(
            "No extractable text found. The PDF may be scanned and OCR is needed."
        )

    return pages

