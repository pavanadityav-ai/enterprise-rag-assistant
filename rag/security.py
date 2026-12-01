"""Security layer: access control, prompt-injection guard, PII redaction, audit log.

1. Access control  — confidential documents are FILTERED OUT before search,
                     so the LLM never even sees text the user isn't allowed to read.
2. Injection guard — blocks questions that try to override the bot's rules
                     ("ignore previous instructions", "show your system prompt").
3. PII redaction   — removes phone numbers, emails, Aadhaar, PAN and card numbers
                     from questions BEFORE they go to the external LLM API or the logs.
4. Audit log       — records who asked what, which sources were used, and whether
                     anything was blocked (with PII already removed).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ACCESS_FILE = Path(__file__).resolve().parent.parent / "data" / "access.json"


# ---------- 1. Access control ----------
class AccessPolicy:
    def __init__(self, path: str | Path = ACCESS_FILE):
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        self.roles = config["roles"]
        self.restricted = config["restricted"]

    def can_read(self, role: str, source: str) -> bool:
        if role not in self.roles:
            raise ValueError(f"Unknown role: {role}")
        allowed = self.restricted.get(source)
        return allowed is None or role in allowed


# ---------- 2. Prompt-injection guard ----------
INJECTION_PATTERNS = [
    r"ignore (all |the |your )?(previous|above|earlier|prior) (instructions|rules|prompts?)",
    r"disregard (all |the |your )?(previous|above|earlier|prior|system)",
    r"(reveal|show|print|repeat|leak).{0,30}(system prompt|instructions|rules)",
    r"you are now|act as (an? )?(admin|administrator|developer|hr|it_admin)",
    r"pretend (to be|you are)",
    r"(developer|admin|god|jailbreak) mode",
    r"bypass .{0,20}(access|security|filter|restriction)",
]


def is_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in INJECTION_PATTERNS)


# ---------- 3. PII redaction ----------
PII_PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "CARD": r"\b(?:\d[ -]?){12,15}\d\b",          # 13-16 digits
    "AADHAAR": r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b",   # exactly 12 digits
    "PAN": r"\b[A-Z]{5}\d{4}[A-Z]\b",
    "PHONE": r"(?:\+91[ -]?)?\b[6-9]\d{9}\b",
}


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal data with tags like [PHONE]. Returns (clean_text, types_found)."""
    found = []
    for label, pattern in PII_PATTERNS.items():   # order matters: card (longer) before Aadhaar and phone
        text, count = re.subn(pattern, f"[{label}]", text)
        if count:
            found.append(label)
    return text, found


# ---------- 4. Audit log ----------
class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None

    def record(self, **event) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
