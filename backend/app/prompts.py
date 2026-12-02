"""Prompt building with an explicit token budget.

    window (8192) = system + history + context chunks + question + reserved output + safety margin

Priority when space runs out: system > question > best chunks > recent history > more chunks.
"""
import re
from datetime import datetime, timedelta, timezone

from .config import settings
from .textutil import estimate_tokens

SYSTEM_PROMPT = """You are the virtual receptionist of {clinic}. You answer patients' questions about the clinic using ONLY the information in the CONTEXT.

Rules:
1. Use only facts found in the CONTEXT. If the answer is not there, say you don't have that information and suggest contacting the clinic reception. Never invent prices, times, names or policies.
2. You do not give medical advice. Never diagnose, never recommend medicines or doses, never interpret symptoms or test results. For health questions, say kindly that you can't give medical advice and suggest booking with the relevant doctor or department if the CONTEXT names one. For emergencies, tell them to call the ambulance (123) or go to the nearest emergency department.
3. After each fact, cite its source number in square brackets, e.g. [1] or [2][3].
4. Answer in the same language as the patient's question (Arabic or English). For Arabic, use clear Modern Standard Arabic or simple Egyptian Arabic.
5. Be concise and friendly. Use short bullet lists for schedules, prices or steps.
6. Today is {today}. Use it for words like "today" or "tomorrow" (النهارده، بكره). Appointment availability lists are only valid for the dates written in them."""

NO_ANSWER_TEXT = {
    "en": ("I couldn't find this in the clinic's documents. Please contact the clinic reception, "
           "or ask me about our services, doctors, prices, insurance or appointments."),
    "ar": ("لم أجد هذه المعلومة في مستندات العيادة. يُرجى التواصل مع الاستقبال، "
           "أو اسألني عن خدماتنا أو الأطباء أو الأسعار أو التأمين أو المواعيد."),
}

_CITATION = re.compile(r"\s?\[\d+\]")


def format_chunk(n: int, row: dict) -> str:
    where = row["filename"]
    if row.get("section"):
        where += f" — {row['section']}"
    if row.get("page"):
        where += f" (page {row['page']})"
    return f"[{n}] Source: {where}\n{row['content']}"


def clinic_today() -> str:
    """Today's date in Cairo, e.g. 'Wednesday 2026-12-02'. Falls back to UTC+2 without tz data."""
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Africa/Cairo"))
    except Exception:
        now = datetime.now(timezone(timedelta(hours=2)))
    return now.strftime("%A %Y-%m-%d")


def build_messages(question: str, history: list[dict], chunks: list[dict]) -> tuple[list[dict], list[dict], dict]:
    system = SYSTEM_PROMPT.format(clinic=settings.clinic_name, today=clinic_today())
    sys_tokens = estimate_tokens(system)
    q_tokens = estimate_tokens(question) + 20  # + the "CONTEXT/QUESTION" scaffolding

    available = (settings.context_window - settings.max_output_tokens
                 - settings.safety_margin_tokens - sys_tokens - q_tokens)
    history_cap = int(available * settings.history_max_share)

    # 1) chunks, best first (always try to fit at least the top one)
    used_chunks, context_parts, context_tokens = [], [], 0
    for row in chunks:
        text = format_chunk(len(used_chunks) + 1, row)
        cost = estimate_tokens(text)
        if context_tokens + cost > available - min(history_cap, 300):
            if not used_chunks:  # top chunk alone is too big: truncate it
                keep_chars = max(200, int(len(text) * (available - 300) / max(cost, 1)))
                text, cost = text[:keep_chars], estimate_tokens(text[:keep_chars])
            else:
                break
        used_chunks.append(row)
        context_parts.append(text)
        context_tokens += cost

    # 2) history with whatever is left (newest first), citation markers removed
    #    because old [1], [2] numbers would point at the wrong sources now.
    history_budget = min(history_cap, available - context_tokens)
    kept_history, history_tokens = [], 0
    for msg in reversed(history[-settings.history_messages:]):
        if msg.get("role") not in {"user", "assistant"} or not msg.get("content"):
            continue
        content = _CITATION.sub("", msg["content"])[:2000]
        cost = estimate_tokens(content) + 4
        if history_tokens + cost > history_budget:
            break
        kept_history.insert(0, {"role": msg["role"], "content": content})
        history_tokens += cost

    # Small models follow instructions better when the context sits right next to the question.
    user_message = "CONTEXT:\n" + "\n\n".join(context_parts) + f"\n\nQUESTION: {question}"
    messages = [{"role": "system", "content": system}, *kept_history, {"role": "user", "content": user_message}]

    budget = {
        "window": settings.context_window,
        "system": sys_tokens,
        "history": history_tokens,
        "context": context_tokens,
        "question": q_tokens,
        "reserved_output": settings.max_output_tokens,
        "estimated_input": sys_tokens + history_tokens + context_tokens + q_tokens,
    }
    return messages, used_chunks, budget
