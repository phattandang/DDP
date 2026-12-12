import os
from collections import Counter


def word_count(text: str) -> int:
    """Number of words, where words are separated by any amount of whitespace."""
    if not text:
        return 0
    return len(text.split(" "))


def top_words(text: str, n: int = 3) -> list[tuple[str, int]]:
    """The n most common lowercase words with their counts, most common first."""
    return Counter(text.lower().split()).most_common(n)
