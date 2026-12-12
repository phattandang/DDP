from textkit import slugify


def test_plain_word_is_unchanged():
    assert slugify("hello") == "hello"


def test_punctuation_collapses_to_single_dashes():
    assert slugify("Hello, World!") == "hello-world"


def test_leading_and_trailing_symbols_are_trimmed():
    assert slugify("  --Data Science 101--  ") == "data-science-101"
