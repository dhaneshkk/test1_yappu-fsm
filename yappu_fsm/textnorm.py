"""Word normalisation shared by the Index builder and the linker."""


def _sing(w: str) -> str:
    """Crude singular, applied the same way to Index keys and to note words ("stones", "calculi", "veins")."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("uli"):
        return w[:-1] + "us"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "ys", "'s")):
        return w[:-1]
    return w


def sing_key(phrase: str) -> str:
    return " ".join(_sing(w) for w in phrase.split())
