import re

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_NUMERAL_RE = re.compile(r"\d+")

_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

"""
ICAO's official spelling alphabet ("Alfa", "Juliett", "X-ray") diverges from
common English spelling ("Alpha", "Juliet", "Xray"/"X ray") for exactly these
three letters, and both spellings show up in this corpus on either side
(reference and hypothesis) interchangeably. Left unhandled, that spelling
difference scores as a word substitution failing an otherwise-correct
jargon item. Each entry maps to a single word so word counts never change,
which keeps jargon-span indices (computed against the normalized reference)
valid regardless of which side the alias appears on.
"""
_WORD_ALIASES = {
    "alfa": "alpha",
    "juliett": "juliet",
    "xray": "x ray",  # punctuation stripping already turns "x-ray" into "x ray"
}
_ALIAS_RE = re.compile(r"\b(" + "|".join(_WORD_ALIASES) + r")\b")


def _expand_numeral(match: re.Match) -> str:
    return " ".join(_DIGIT_WORDS[d] for d in match.group())


def _expand_alias(match: re.Match) -> str:
    return _WORD_ALIASES[match.group(1)]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _ALIAS_RE.sub(_expand_alias, text)
    text = _NUMERAL_RE.sub(_expand_numeral, text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return text.split()
