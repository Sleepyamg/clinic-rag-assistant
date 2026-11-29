"""Small text helpers: Arabic normalization, language detection, token estimation."""
import re

_ARABIC_CHARS = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN_CHARS = re.compile(r"[A-Za-z]")
_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_ALEF_FORMS = re.compile(r"[إأآٱ]")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)

# Tiny stopword lists so keyword search focuses on meaningful words.
STOPWORDS = {
    # English
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "and", "or",
    "do", "does", "did", "i", "you", "we", "my", "your", "it", "can", "what", "how", "when", "where",
    "which", "who", "with", "at", "by", "from", "me", "about", "there", "any", "have", "has", "this",
    "that", "if", "will", "should", "much", "many",
    # Arabic (normalized forms)
    "في", "من", "علي", "الي", "عن", "مع", "هل", "ما", "ماذا", "كيف", "متي", "اين", "هو", "هي", "انا",
    "انت", "هذا", "هذه", "ذلك", "التي", "الذي", "او", "ثم", "كم", "لو", "ايه", "فيه", "عايز", "ممكن",
}


def normalize_for_search(text: str) -> str:
    """Unify Arabic letter variants and strip diacritics so 'أسعار' matches 'اسعار'."""
    t = _AR_DIACRITICS.sub("", text)
    t = t.replace("ـ", "")  # tatweel
    t = _ALEF_FORMS.sub("ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه")
    return t.lower()


def keyword_terms(text: str, limit: int = 24) -> list[str]:
    terms = [w for w in _WORDS.findall(normalize_for_search(text)) if len(w) > 1 and w not in STOPWORDS]
    return list(dict.fromkeys(terms))[:limit]  # dedupe, keep order


def is_arabic(text: str) -> bool:
    return len(_ARABIC_CHARS.findall(text)) > len(_LATIN_CHARS.findall(text))


def estimate_tokens(text: str) -> int:
    """Rough, deliberately conservative token estimate (no tokenizer needed).

    English ≈ 3.5-4 chars/token; Arabic uses more tokens per character, so we count it at ~2.5.
    The real numbers come back from the LLM in every response and are exported as metrics,
    so you can compare estimate vs. reality in Grafana and tune these ratios.
    """
    if not text:
        return 0
    arabic = len(_ARABIC_CHARS.findall(text))
    other = len(text) - arabic
    return int(arabic / 2.5 + other / 3.5) + 4
