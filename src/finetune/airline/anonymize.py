"""Pseudonymize personal data in canonical orders before they are used for training.

Names, contact details, birth dates, loyalty numbers, booking references and document
numbers are replaced by deterministic pseudonyms (same value + salt -> same pseudonym, so
references stay consistent). The replaced values are also scrubbed from free text such as
history descriptions and, if the raw view is used, from the raw record of the same order.
Remaining e-mail addresses, phone numbers and card-like numbers are redacted.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
from typing import Any

# Syllables for pseudonym names: ~30^2-30^3 combinations, so collisions are negligible.
SYLLABLES = [
    "ka",
    "lo",
    "mi",
    "ra",
    "ti",
    "no",
    "sa",
    "ve",
    "da",
    "ri",
    "an",
    "el",
    "or",
    "us",
    "ba",
    "ne",
    "li",
    "ta",
    "zo",
    "ma",
    "ko",
    "ha",
    "ju",
    "re",
    "si",
    "fa",
    "go",
    "pe",
    "yu",
    "dor",
]
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
CARD_RE = re.compile(r"(?<!\w)\d(?:[ -]?\d){12,18}(?!\w)")
PHONE_RE = re.compile(r"\+\d[\d ()-]{7,}\d")
SAFE_EMAIL_DOMAIN = "@example.com"

PAX_FIELDS = (
    "given_name",
    "surname",
    "email",
    "phone",
    "birth_date",
    "loyalty_number",
    "document_number",
)


class Anonymizer:
    def __init__(self, salt: str):
        self.salt = salt.encode()

    def _digest(self, kind: str, value: str) -> bytes:
        return hmac.new(self.salt, f"{kind}:{value}".encode(), hashlib.sha256).digest()

    def same_shape(self, kind: str, value: str) -> str:
        """Replace letters/digits with pseudo-random ones of the same class."""
        digest = self._digest(kind, value)
        out = []
        for i, ch in enumerate(value):
            b = digest[i % len(digest)] ^ (i * 31 % 256)
            if ch.isdigit():
                out.append(str(b % 10))
            elif ch.isupper():
                out.append(chr(ord("A") + b % 26))
            elif ch.islower():
                out.append(chr(ord("a") + b % 26))
            else:
                out.append(ch)
        return "".join(out)

    def fake_name(self, kind: str, value: str) -> str:
        digest = self._digest(kind, value.strip().lower())
        n = 2 + digest[0] % 2
        return "".join(SYLLABLES[digest[i + 1] % len(SYLLABLES)] for i in range(n)).capitalize()

    def pseudonym(self, field: str, value: str) -> str:
        if field in ("given_name", "surname"):
            return self.fake_name(field, value)
        if field == "email":
            return f"pax.{self._digest(field, value.lower()).hex()[:10]}{SAFE_EMAIL_DOMAIN}"
        if field == "birth_date":
            return f"{value[:4]}-01-01"  # keep the year (drives passenger type), drop the rest
        return self.same_shape(field, value)

    # ------------------------------------------------------------ public API

    def anonymize_order(self, order: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """Return (pseudonymized order, {original value: pseudonym}) for one canonical order."""
        o = copy.deepcopy(order)
        repl: dict[str, str] = {}

        def swap(field: str, value: Any) -> Any:
            if value in (None, ""):
                return value
            original = str(value)
            new = self.pseudonym(field, original)
            if len(original) >= 2 and new != original:
                repl[original] = new
            return new

        o["order_id"] = swap("order_id", o["order_id"])
        for pax in o["passengers"]:
            for field in PAX_FIELDS:
                if field in pax:
                    pax[field] = swap(field, pax[field])
        for doc in o["documents"]:
            if "doc_id" in doc:
                doc["doc_id"] = swap("doc_id", doc["doc_id"])
        # Scrub free text everywhere; pseudonyms set above are protected from redaction.
        return self.scrub_obj(o, repl), repl

    def scrub_text(self, text: str, repl: dict[str, str]) -> str:
        protected = set(repl.values())
        if repl:
            alts = "|".join(re.escape(k) for k in sorted(repl, key=len, reverse=True))
            text = re.sub(rf"(?<!\w)(?:{alts})(?!\w)", lambda m: repl[m.group(0)], text)
        text = EMAIL_RE.sub(
            lambda m: (
                m.group(0) if m.group(0).endswith(SAFE_EMAIL_DOMAIN) else "redacted@example.com"
            ),
            text,
        )
        text = CARD_RE.sub(
            lambda m: m.group(0) if m.group(0) in protected else "[REDACTED_NUMBER]", text
        )
        return PHONE_RE.sub(
            lambda m: m.group(0) if m.group(0) in protected else "[REDACTED_PHONE]", text
        )

    def scrub_obj(self, obj: Any, repl: dict[str, str]) -> Any:
        if isinstance(obj, dict):
            return {k: self.scrub_obj(v, repl) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.scrub_obj(v, repl) for v in obj]
        if isinstance(obj, str):
            return self.scrub_text(obj, repl)
        return obj

    def scrub_raw(self, raw: dict[str, Any], repl: dict[str, str]) -> dict[str, Any]:
        """Apply one order's replacements (from anonymize_order) to its raw record."""
        return json.loads(self.scrub_text(json.dumps(raw, ensure_ascii=False), repl))
