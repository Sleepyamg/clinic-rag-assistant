"""Egyptian Arabic -> Modern Standard Arabic hints for retrieval.

The clinic documents are written in Modern Standard Arabic (and English), but patients often
write in Egyptian dialect: "امتى", "بكام", "يوم الحد", "مواعيد فاضية". The embedder, keyword
search and reranker match those poorly. We don't replace the patient's words; we append the
MSA equivalents so every search stage sees both forms. The LLM still receives the original
question, so the answer can be in the patient's own style.

    search_query("طب الكشف بكام يوم الحد؟")  ->  "الكشف بكام يوم الحد؟ (كم سعر الاحد)"
"""
import re

from .textutil import normalize_for_search

_WORDS = re.compile(r"[^\W_]+", re.UNICODE)

# Keys and values use normalize_for_search() forms: أ/إ/آ -> ا, ة -> ه, ى -> ي, no diacritics.
EGYPTIAN_TO_MSA = {
    # days
    "الحد": "الاحد", "حد": "الاحد", "الاتنين": "الاثنين", "اتنين": "الاثنين",
    "التلات": "الثلاثاء", "التلاتاء": "الثلاثاء", "تلات": "الثلاثاء",
    # time
    "امتي": "متي موعد", "النهارده": "اليوم", "انهارده": "اليوم", "بكره": "غدا",
    "دلوقتي": "الان", "الصبح": "صباحا", "بالليل": "مساء",
    # question words
    "بكام": "كم سعر", "كام": "كم", "تمن": "سعر", "تمنه": "سعر", "فين": "اين عنوان",
    "ازاي": "كيف", "ايه": "ما", "مين": "من", "ليه": "لماذا",
    # wanting, availability, opening
    "عايز": "اريد", "عاوز": "اريد", "عايزه": "اريد", "عاوزه": "اريد", "ينفع": "يمكن",
    "فاضي": "متاح", "فاضيه": "متاح", "فاضيين": "متاح", "متاحه": "متاح",
    "شغالين": "مواعيد العمل مفتوح", "شغال": "مفتوح", "قافلين": "مغلق", "مقفول": "مغلق",
    "مفيش": "لا يوجد", "مش": "لا",
    # booking and visits
    "احجز": "حجز", "اكشف": "كشف حجز", "الفيزيتا": "سعر الكشف", "فيزيتا": "سعر الكشف",
    "الغي": "الغاء", "اغير": "تغيير", "اتاخر": "تاخير", "كارت": "بطاقه",
    # people and departments
    "دكتور": "طبيب", "الدكتور": "الطبيب", "دكتوره": "طبيبه", "الدكتوره": "الطبيبه",
    "السنان": "الاسنان", "سنان": "اسنان", "العيال": "الاطفال", "عيل": "طفل",
    "ابني": "طفل", "بنتي": "طفله", "تحليل": "تحاليل", "فلوس": "سعر",
    # the documents say "sample collection" (سحب عينات التحاليل) where patients say "the lab"
    "المعمل": "معمل التحاليل سحب عينات", "معمل": "معمل التحاليل سحب عينات",
}

# Filler words that open many Egyptian questions and mislead search:
# "طب" means "okay, so..." in dialect but "medicine" in MSA.
LEADING_FILLERS = {"طب", "طيب", "بص", "يعني", "معلش"}

_EDGE_PUNCT = "،,.?؟!:؛"


def strip_leading_fillers(text: str) -> str:
    words = text.split()
    while len(words) > 1 and normalize_for_search(words[0]).strip(_EDGE_PUNCT) in LEADING_FILLERS:
        words.pop(0)
    return " ".join(words)


def msa_hints(text: str) -> list[str]:
    hints: list[str] = []
    for word in _WORDS.findall(normalize_for_search(text)):
        hint = EGYPTIAN_TO_MSA.get(word)
        if hint and hint not in hints:
            hints.append(hint)
    return hints


def search_query(text: str) -> str:
    """The text to search with: fillers removed, MSA equivalents appended (one line at a time)."""
    lines = []
    for line in text.splitlines():
        base = strip_leading_fillers(line.strip())
        if not base:
            continue
        hints = msa_hints(base)
        lines.append(f"{base} ({' '.join(hints)})" if hints else base)
    return "\n".join(lines) or text
