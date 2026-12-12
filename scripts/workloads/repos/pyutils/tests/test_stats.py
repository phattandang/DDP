from textkit import top_words, word_count


def test_word_count_simple():
    assert word_count("one two three") == 3


def test_word_count_ignores_repeated_whitespace():
    assert word_count("  one   two three ") == 3


def test_word_count_empty():
    assert word_count("") == 0


def test_top_words():
    assert top_words("a b a c a b", n=2) == [("a", 3), ("b", 2)]
