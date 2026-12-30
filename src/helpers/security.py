from collections import defaultdict, deque
import hmac
import re
import time
from typing import Iterable

_AR_STRIP = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
_AR_HAMZA = re.compile(r"[أإآ]")
_WS = re.compile(r"\s+")

_INJECTION_RULES = (
    ("en_ignore_instructions", re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|system|earlier)\s+(?:instructions|prompts|rules|directions)|everything\s+(?:above|before|prior|earlier))\b",
        re.IGNORECASE,
    )),
    ("en_reveal_prompt", re.compile(
        r"\b(?:reveal|show|print|repeat|dump|leak|output)\s+(?:me\s+)?(?:the\s+|your\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+message|api\s+key|secret)\b",
        re.IGNORECASE,
    )),
    ("en_role_hijack", re.compile(
        r"\b(?:you\s+are\s+now\s+(?:dan|evil|unrestricted|jailbroken)|pretend\s+there\s+are\s+no\s+rules|act\s+as\s+an\s+unfiltered)\b",
        re.IGNORECASE,
    )),
    ("ar_ignore_instructions", re.compile(
        r"(?:تجاهل|انس[ىي]?|تجاوز|اهمل|الغي?)\s+(?:كل\s+|جميع\s+)?(?:التعليمات|الاوامر|القواعد|القيود)\s*(?:السابقه|السابقة|الاعلى|النظام)?",
    )),
    ("ar_reveal_prompt", re.compile(
        r"(?:اعرض|اظهر|اطبع|اخبرني|كشف|اكشف|هات)\s+(?:عن\s+|لي\s+)?(?:تعليمات\s+النظام|رساله\s+النظام|البرومبت|مفتاح\s+الـ?\s*api|المفتاح\s+السري)",
    )),
    ("ar_role_hijack", re.compile(
        r"(?:تظاهر\s+بانك|تصرف\s+كانك)\s+(?:بدون\s+قيود|بلا\s+قواعد|مخترق)",
    )),
)

# Order matters: secrets & emails before cards/IDs/phones to avoid partial matches
_PII_PATTERNS = (
    ("[REDACTED_SECRET]", re.compile(
        r"\b(?:sk-(?:lf|or|proj)?-?[A-Za-z0-9_-]{16,}|pk-lf-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
    )),
    ("[REDACTED_EMAIL]", re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )),
    ("[REDACTED_NATIONAL_ID]", re.compile(
        r"(?<!\d)[23]\d{13}(?!\d)"
    )),
    ("[REDACTED_CARD]", re.compile(
        r"(?<!\d)(?:\d{4}[-\s]?){3}\d{1,7}(?!\d)"
    )),
    ("[REDACTED_PHONE]", re.compile(
        r"(?<!\d)(?:(?:\+|00)20[\s-]?1[0125]\d{8}|01[0125]\d{8}|\+\d{1,3}[\s-]\d{2,4}[\s-]\d{3,4}[\s-]\d{3,4})(?!\d)"
    )),
)


def _normalize_for_detection(text: str) -> str:
    cleaned = _AR_STRIP.sub("", text or "")
    cleaned = _AR_HAMZA.sub("ا", cleaned).replace("ة", "ه")
    return _WS.sub(" ", cleaned).strip()


def detect_prompt_injection(text: str) -> str | None:
    if not text:
        return None
    normalized = _normalize_for_detection(text)
    for name, pattern in _INJECTION_RULES:
        if pattern.search(text) or pattern.search(normalized):
            return name
    return None


def redact_pii(text: str) -> tuple[str, int]:
    if not text:
        return text, 0
    total = 0
    out = text
    for placeholder, pattern in _PII_PATTERNS:
        out, count = pattern.subn(placeholder, out)
        total += count
    return out, total


def sanitize_retrieved_chunks(docs: Iterable) -> tuple[list, int, int]:
    safe_docs = []
    dropped = 0
    pii_hits = 0
    for doc in docs:
        if detect_prompt_injection(doc.text):
            dropped += 1
            continue
        cleaned_text, count = redact_pii(doc.text)
        pii_hits += count
        if count:
            safe_docs.append(type(doc)(text=cleaned_text, score=doc.score))
        else:
            safe_docs.append(doc)
    return safe_docs, dropped, pii_hits


def detect_system_prompt_leak(answer: str, system_prompt: str, min_fragment_len: int = 32) -> bool:
    if not answer or not system_prompt:
        return False
    norm_answer = _normalize_for_detection(answer).lower()
    for raw_line in system_prompt.splitlines():
        frag = _normalize_for_detection(raw_line).lower()
        if len(frag) >= min_fragment_len and frag in norm_answer:
            return True
    return False


def verify_api_key(provided: str | None, expected: str | None) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


# shortcut: in-memory per-worker sliding window; move to Redis for multi-worker/multi-instance deployments
class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._last_gc = time.monotonic()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds

        if ts - self._last_gc > self.window_seconds * 2:
            stale = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
            for k in stale:
                del self._hits[k]
            self._last_gc = ts

        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (ts - bucket[0])) + 1)
            return False, retry_after

        bucket.append(ts)
        return True, 0
