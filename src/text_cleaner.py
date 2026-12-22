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

    # Control characters can appear in extracted PDF text (null bytes,
    # bells, escape codes, DEL/C1 controls from a broken content stream)
    # and break downstream tools or pollute embedding tokens; only null
    # bytes were replaced, so the rest survived into the index. Replace
    # them with a space (not nothing, so "hello\x01world" stays two
    # words), keeping tab/newline/carriage-return for the whitespace
    # normalisation below. Unicode line/paragraph separators are real
    # line breaks, so they become newlines instead of unknown tokens.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)
    text = re.sub(r"[\u2028\u2029]", "\n", text)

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
    # next line continues in lowercase, so name splits ("Marie-\nCurie")
    # keep their hyphen. The lowercase check must not be ASCII-only:
    # "caf-\né" in a French/German/Cyrillic PDF stayed split because
    # [a-z] does not match é, so check islower() on the actual character.
    def _rejoin_hyphenated(match: re.Match) -> str:
        if match.group(2).islower():
            return match.group(1) + match.group(2)
        return match.group(0)

    text = re.sub(r"(\w)-[ \t]*\r?\n[ \t]*(\w)", _rejoin_hyphenated, text)

    # Normalize horizontal whitespace while preserving new lines between paragraphs.
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
