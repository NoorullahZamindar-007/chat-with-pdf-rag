from src.text_cleaner import clean_text


def test_clean_text_joins_hyphenated_line_break():
    assert clean_text("exper-\nimental results") == "experimental results"


def test_clean_text_joins_hyphenated_line_break_with_crlf():
    assert clean_text("exper-\r\nimental results") == "experimental results"


def test_clean_text_keeps_deliberate_compound_hyphens():
    assert clean_text("state-of-the-art") == "state-of-the-art"


def test_clean_text_keeps_hyphen_before_capitalized_line_start():
    # A hyphen before a new sentence/paragraph is a real hyphen, not a wrap.
    assert clean_text("Marie-\nCurie") == "Marie-\nCurie"


def test_clean_text_keeps_hyphen_at_paragraph_break():
    assert clean_text("well-\n\nknown") == "well-\n\nknown"


def test_clean_text_folds_ligatures():
    # PyMuPDF often extracts typographic ligatures as single codepoints.
    assert clean_text("ﬁle ﬂow") == "file flow"


def test_clean_text_folds_fullwidth_characters():
    assert clean_text("ＡＩ") == "AI"


def test_clean_text_drops_invisible_format_characters():
    # Soft hyphens / zero-width spaces / stray BOMs from PDF extraction
    # split words into unknown embedding tokens.
    assert clean_text("exam\u00adple word\u200btest \ufeffdone") == "example wordtest done"


def test_clean_text_keeps_zwnj_for_persian_script():
    # ZWNJ is a meaningful joiner in Dari/Persian, not extraction junk.
    assert clean_text("می\u200cخواهم") == "می\u200cخواهم"


def test_clean_text_replaces_control_characters_with_space():
    # Only null bytes were replaced, so bells/escapes/DEL/C1 controls
    # from a broken PDF content stream survived into the index and
    # polluted embedding tokens. They become a space, not nothing, so
    # words either side stay separate; tab/newline are kept.
    assert clean_text("hello\x01\x02world \x07bell\x1b end\x85next") == (
        "hello world bell end next"
    )
    assert clean_text("line one\u2028line two\u2029next") == (
        "line one\nline two\nnext"
    )


def test_clean_text_joins_hyphenated_line_break_before_non_ascii_lowercase():
    # The rejoin check was ASCII-only ([a-z]), so a word hyphenated
    # before é/ü/я stayed split into fragments the embedder cannot
    # match; a capitalised continuation still keeps its hyphen.
    assert clean_text("caf-\né") == "café"
    assert clean_text("Mäd-\nchen") == "Mädchen"
    assert clean_text("Marie-\nCurie") == "Marie-\nCurie"
