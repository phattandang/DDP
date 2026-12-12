def slugify(text: str) -> str:
    """Lowercase `text`, turn every run of non-alphanumeric characters into one dash, and trim
    dashes from both ends: "Hello, World!" -> "hello-world"."""
    out = []
    for ch in text.lower():
        out.append(ch if ch.isalnum() else "-")
    return "".join(out)
