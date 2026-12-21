import re
import unicodedata


def clean_text(text: str) -> str:
    """Clean PDF text without changing the meaning of the sentence."""
    # A non-string value (an int page number passed as text by a JSON
    # retriever, for example) used to crash on .replace with a bare
    # AttributeError; there is no text to clean, so return empty and let
    # the caller skip the page instead of dropping the whole document.
    if not isinstance(text, str):
        return ""
    if not text:
        return ""

    # Null bytes can appear in extracted PDF text and break downstream tools.
    text = text.replace("\x00", " ")

    # Invisible format characters ride along in extracted PDF text: a
    # soft hyphen (U+00AD, inserted at typeset line-break points), a
    # zero-width space / word joiner, and a stray byte-order mark all
    # split words into unknown tokens for the embedder ("exam\u00adple"
    # never matches a query for "example"). They carry no meaning once
    # the text is extracted, so drop them. ZWNJ/ZWJ are deliberately
    # kept: they are meaningful joiners in Persian/Dari/Arabic script.
    text = re.sub(r"[\u00ad\u200b\u2060\ufeff]", "", text)

    # Fold compatibility characters (ﬁ -> fi, ﬂ -> fl, full-width forms) so
    # PDF ligature glyphs do not become unknown tokens for the embedder.
    text = unicodedata.normalize("NFKC", text)

    # Rejoin words split by a hyphen at a line break ("exper-\nimental" ->
    # "experimental"). Justified PDF text commonly hyphenates this way, and
    # the fragments hurt embedding quality and retrieval. Only join when the
    # next line continues in lowercase, so deliberate compounds ("state-\nof
    # the art") and name splits ("Marie-\nCurie") keep their hyphen.
    text = re.sub(r"(\w)-[ \t]*\r?\n[ \t]*([a-z])", r"\1\2", text)

    # Normalize horizontal whitespace while preserving new lines between paragraphs.
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
