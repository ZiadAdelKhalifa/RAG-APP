from collections import defaultdict, deque
import hashlib
import hmac
import logging
import math
import re
import time
from typing import Iterable
import uuid

logger = logging.getLogger("uvicorn.error")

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


# fallback used when REDIS_URL is unset or Redis is temporarily unreachable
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


_REDIS_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local max_req = tonumber(ARGV[3])
local member = ARGV[4]
local cutoff = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local count = redis.call('ZCARD', key)
if count >= max_req then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local oldest_ms = tonumber(oldest[2]) or now_ms
  local retry_ms = math.max(1000, window_ms - (now_ms - oldest_ms))
  return {0, retry_ms}
end
redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms + 1000)
return {1, 0}
"""


class RedisSlidingWindowRateLimiter:
    def __init__(
        self,
        redis_url: str | None = None,
        max_requests: int = 60,
        window_seconds: int = 60,
        redis_client=None,
        fallback: SlidingWindowRateLimiter | None = None,
        key_prefix: str = "rag:rl:",
    ):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.key_prefix = key_prefix
        self.fallback = fallback or SlidingWindowRateLimiter(self.max_requests, self.window_seconds)
        if redis_client is not None:
            self._redis = redis_client
        else:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )

    def _hash_key(self, raw_key: str) -> str:
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
        return f"{self.key_prefix}{digest}"

    async def allow(self, key: str, now_ms: int | None = None) -> tuple[bool, int]:
        ts_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        window_ms = self.window_seconds * 1000
        member = f"{ts_ms}:{uuid.uuid4().hex[:8]}"
        try:
            res = await self._redis.eval(
                _REDIS_SLIDING_WINDOW_LUA,
                1,
                self._hash_key(key),
                ts_ms,
                window_ms,
                self.max_requests,
                member,
            )
            allowed = bool(int(res[0]))
            retry_after = 0 if allowed else max(1, int(math.ceil(int(res[1]) / 1000)))
            return allowed, retry_after
        except Exception as exc:
            logger.warning(f"Redis rate limiter unavailable, falling back to in-memory: {exc}")
            return self.fallback.allow(key)

    async def aclose(self):
        await self._redis.aclose()
