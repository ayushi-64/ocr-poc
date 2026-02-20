# ============================================================
# SCHEMA v1.0 — EXTENDED DATE EXTRACTION + ACTIONS
# - schema_version stays "1.0"
# - key_dates populated for non-bank docs too
# - no key_dates type="other" (PO request)
# - better medical classification
# - unique titles include a date (when available)
# - one_line_summary trimmed, no PII
# ============================================================

import os
import re
import json
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple

# -----------------------------
# CONFIG
# -----------------------------
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4.1-mini")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.1"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "2"))
TIMEZONE_DEFAULT = "Europe/London"
SCHEMA_VERSION = "1.0"
SUMMARY_MAX_LEN = 90
RENEW_SOON_DAYS_ID = 180
RENEW_SOON_DAYS_INS = 60

ALLOW_PII_SUBJECT = os.environ.get("ALLOW_PII_SUBJECT", "0").strip() in ("1", "true", "TRUE", "yes", "YES")


# -----------------------------
# ROUTING + SAFETY CONFIG
# -----------------------------
MAX_OCR_CHARS_TO_LLM = int(os.environ.get("MAX_OCR_CHARS_TO_LLM", "12000"))  # keep stable, control cost
UNSTRUCTURED_SCORE_THRESHOLD = float(os.environ.get("UNSTRUCTURED_SCORE_THRESHOLD", "1.6"))

# Tags must be non-PII and from allowlist only
ALLOWED_TAGS = {
    "pdf", "image", "text", "note", "scan", "ocr",
    "unstructured", "structured",
    "handwritten", "printed", "form", "table",
    "web", "code", "slide",
    "finance", "bill", "identity", "receipt", "appointment", "medical",
    "insurance", "travel", "education", "legal", "certificate", "personal", "other",
    "notes", "handwritten", "printed", "slide", "ppt", "presentation",
    "blog", "article", "documentation", "api", "technical",
    "guide", "tutorial", "spec", "reference"

}

# -----------------------------
# ENUMS / SCHEMA
# -----------------------------
ALLOWED_CATEGORIES = {
    "finance", "bill", "identity", "receipt", "appointment", "medical", "travel",
    "education", "legal", "certificate", "insurance", "personal", "other"
}
ALLOWED_ACTIONS = {"pay", "review", "renew", "file", "attend"}

# date types allowed (NO "other")
ALLOWED_DATE_TYPES = {
    "statement_start", "statement_end",
    "issue", "expiry",
    "due",
    "policy_start", "policy_end",
    "report_date",
    "appointment",
}

SCHEMA_KEYS = [
    "schema_version",
    "category",
    "subtype",
    "subject",                # NEW
    "document_title",
    "issuer_name",
    "tags",
    "key_dates",
    "one_line_summary",
    "action_suggestion",
    "confidence_overall",
]


# -----------------------------
# OPENAI CLIENT (optional)
# -----------------------------
def get_openai_client():
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception as e:
        raise RuntimeError("OpenAI client init failed. Set OPENAI_API_KEY and install openai.") from e

client = get_openai_client()

# -----------------------------
# SUBJECT (PII allowed only behind flag)
# -----------------------------

_NAME_STOPWORDS = {
    "bank", "statement", "passport", "driving", "licence", "license", "dvla",
    "government", "india", "republic", "medical", "report", "patient",
    "account", "summary", "opening", "closing", "balance"
}

def _normalize_person_name(s: str) -> Optional[str]:
    if not s:
        return None

    s = re.sub(r"\s+", " ", s).strip()

    # Drop obvious non-name noise
    if len(s) < 3:
        return None
    if any(tok.lower() in _NAME_STOPWORDS for tok in s.split()):
        # allow if it's mixed but mostly name-like; don't hard-reject
        pass

    # Remove digits-heavy strings
    if re.search(r"\d", s):
        return None

    # Remove common label tails
    s = re.sub(r"\b(MR|MRS|MS|MISS|DR)\b\.?", "", s, flags=re.I).strip()

    # Title-case but keep all-caps short names ok
    if s.isupper() and 2 <= len(s.split()) <= 4:
        s = s.title()

    # sanity: 2–5 tokens is typical for full name
    tokens = s.split()
    if not (1 <= len(tokens) <= 5):
        return None

    # avoid single generic tokens
    if len(tokens) == 1 and len(tokens[0]) < 3:
        return None

    return s[:80]

def _extract_name_by_labels(text: str, label_patterns: list[str]) -> Optional[str]:
    """
    Looks for patterns like:
      Account Name: John Doe
      Name - John Doe
      Patient Name: Jane Smith
    """
    for pat in label_patterns:
        m = re.search(pat, text, flags=re.I)
        if not m:
            continue
        cand = m.group(1).strip()

        # Stop at common separators/newlines
        cand = cand.split("\n")[0].strip()
        cand = re.sub(r"[|,:;]+$", "", cand).strip()

        # Remove trailing known fields
        cand = re.sub(r"\b(DOB|Date of Birth|Address|Account|Number|No)\b.*$", "", cand, flags=re.I).strip()

        return _normalize_person_name(cand)
    return None

def _extract_name_from_mrz(text: str) -> Optional[str]:
    """
    Passport MRZ: P<COUNTRYSURNAME<<GIVEN<NAMES...
    Example: P<INDDOE<<JOHN<ROBERT<<<<<<
    """
    # Find MRZ line starting with P<
    m = re.search(r"\bP<([A-Z]{3})([A-Z<]{5,})\b", text)
    if not m:
        return None

    payload = m.group(2)
    parts = payload.split("<<", 1)
    if len(parts) != 2:
        return None

    surname_raw = parts[0].replace("<", " ").strip()
    given_raw = parts[1].replace("<", " ").strip()

    surname = " ".join([w for w in surname_raw.split() if w])
    given = " ".join([w for w in given_raw.split() if w])

    full = f"{surname} {given}".strip()
    full = re.sub(r"\s+", " ", full).strip()
    return _normalize_person_name(full.title())


# -----------------------------
# UTIL
# -----------------------------
def clamp_confidence(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        v = 0.65
    return max(0.2, min(0.95, v))

def _safe_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip()
        return s if s else None
    s = str(x).strip()
    return s if s else None

def _lower(x: Any) -> str:
    return (x or "").strip().lower()

def _contains_any(text: str, needles: List[str]) -> bool:
    t = (text or "").lower()
    return any(n.lower() in t for n in needles)
  
def _count_regex(pattern: str, text: str) -> int:
    if not text:
        return 0
    return len(re.findall(pattern, text, flags=re.IGNORECASE))

def _has_any(text: str, needles: List[str]) -> bool:
    return _contains_any(text or "", needles)

def _truncate_for_llm(text: str, max_chars: int) -> str:
    if not text:
        return ""
    t = text.strip()
    if len(t) <= max_chars:
        return t
    # Keep head + tail (helps with headers/footers)
    head = t[: int(max_chars * 0.75)]
    tail = t[-int(max_chars * 0.25) :]
    return head + "\n...\n" + tail

def scrub_obvious_pii(text: str) -> str:
    """
    Lightweight scrub: emails + phone-like patterns.
    (Still not perfect; tags/outputs are additionally sanitized.)
    """
    if not text:
        return ""
    t = text

    # Emails
    t = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[REDACTED_EMAIL]", t, flags=re.I)

    # Phone numbers (very broad)
    t = re.sub(r"\b(\+?\d[\d\s().-]{7,}\d)\b", "[REDACTED_PHONE]", t)

    return t

def _parse_iso(iso: str) -> Optional[date]:
    try:
        return datetime.strptime(iso, "%Y-%m-%d").date()
    except Exception:
        return None

def month_abbr(m: int) -> str:
    return ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][m-1]

def month_full(m: int) -> str:
    return ["January","February","March","April","May","June","July","August","September","October","November","December"][m-1]

def fmt_mon_year(iso: str) -> Optional[str]:
    dt = _parse_iso(iso)
    if not dt:
        return None
    return f"{month_abbr(dt.month)} {dt.year}"

def fmt_title_date_from_iso(iso: Optional[str]) -> str:
    dt = _parse_iso(iso or "")
    if not dt:
        return "Undated"
    return f"{dt.day} {month_full(dt.month)} {dt.year}"

def today_utc_local() -> date:
    return date.today()

# -----------------------------
# DATE PARSING
# -----------------------------
_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8, "aout": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

def _year_2_to_4(yy: int) -> int:
    return 2000 + yy if 0 <= yy <= 29 else 1900 + yy

def _clean_date_token(raw: str) -> str:
    s = (raw or "").strip()
    # remove ordinal suffixes: 1st, 2nd, 3rd, 4th -> 1,2,3,4
    s = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)

   # normalize Sept -> Sep (OCR often outputs Sept)
    s = re.sub(r"\bsept\b", "sep", s, flags=re.IGNORECASE)
    # "20 / 08 / 2024" -> "20/08/2024"
    s = re.sub(r"\s*([./-])\s*", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" ,;")
    return s

def parse_date_text_to_iso(raw: str, prefer_dmy: bool) -> Optional[str]:
    """
    Returns ISO YYYY-MM-DD or None.
    prefer_dmy resolves ambiguous numeric dates like 03/08/2024.
    """
    if not raw or not isinstance(raw, str):
        return None

    s = _clean_date_token(raw)

    # 2024-08-15
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s

    # 15 AUG /AOUT 16  (passport bilingual)
    m = re.fullmatch(
        r"(\d{1,2})\s+([A-Za-z]{3,9})\s*/[A-Za-z]{3,9}\s+(\d{2}|\d{4})",
        s
    )
    if m:
        d = int(m.group(1))
        mon = m.group(2).lower()
        y = int(m.group(3))
        if y < 100:
            y = _year_2_to_4(y)
        if mon in _MONTHS:
            try:
                return date(y, _MONTHS[mon], d).isoformat()
            except Exception:
                return None

    # 15 AUG 2016
    m = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{2}|\d{4})", s)
    if m:
        d = int(m.group(1))
        mon = m.group(2).lower()
        y = int(m.group(3))
        if y < 100:
            y = _year_2_to_4(y)
        if mon in _MONTHS:
            try:
                return date(y, _MONTHS[mon], d).isoformat()
            except Exception:
                return None

    # Aug 1, 2024  OR  August 1 2024
    m = re.fullmatch(r"([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{2}|\d{4})", s)
    if m:
        mon = m.group(1).lower()
        d = int(m.group(2))
        y = int(m.group(3))
        if y < 100:
            y = _year_2_to_4(y)
        if mon in _MONTHS:
            try:
                return date(y, _MONTHS[mon], d).isoformat()
            except Exception:
                return None

    # 15/08/2016 or 15-08-16
    m = re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2}|\d{4})", s)
    if m:
        a = int(m.group(1))
        b = int(m.group(2))
        y = int(m.group(3))
        if y < 100:
            y = _year_2_to_4(y)

        if a > 12 and b <= 12:
            d, mo = a, b
        elif b > 12 and a <= 12:
            d, mo = b, a
        else:
            d, mo = (a, b) if prefer_dmy else (b, a)

        try:
            return date(y, mo, d).isoformat()
        except Exception:
            return None

    return None


_DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{2,4}\b"),
    re.compile(r"\b\d{1,2}\s+[A-Za-z]{3,9}\s*/[A-Za-z]{3,9}\s+\d{2,4}\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{2,4}\b"),
    # optional: also catch "Aug 1, 2024" / "August 1 2024" strings in text
    re.compile(r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}\b"),
]

def extract_date_strings(text: str, limit: int = 200) -> List[str]:
    if not text:
        return []
    found: List[str] = []
    for pat in _DATE_PATTERNS:
        for m in pat.finditer(text):
            found.append(_clean_date_token(m.group(0)))
            if len(found) >= limit:
                break
        if len(found) >= limit:
            break

    out: List[str] = []
    seen = set()
    for x in found:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out

def extract_isos_from_text(text: str, prefer_dmy: bool) -> List[str]:
    isos: List[str] = []
    for raw in extract_date_strings(text):
        iso = parse_date_text_to_iso(raw, prefer_dmy=prefer_dmy)
        if iso:
            isos.append(iso)
    return sorted(set(isos))

# -----------------------------
# KEYWORD WINDOWS
# -----------------------------
def windows_around_keywords(ocr_text: str, keywords: List[str], window_chars: int = 260) -> List[str]:
    t = ocr_text or ""
    low = t.lower()
    out: List[str] = []
    for kw in keywords:
        kwl = kw.lower()
        start = 0
        while True:
            idx = low.find(kwl, start)
            if idx == -1:
                break
            a = max(0, idx - window_chars)
            b = min(len(t), idx + len(kwl) + window_chars)
            out.append(t[a:b])
            start = idx + len(kwl)
    return out

def pick_best_date_near_keywords(
    ocr_text: str,
    keywords: List[str],
    prefer_dmy: bool,
    prefer: str
) -> Optional[str]:
    wins = windows_around_keywords(ocr_text, keywords)
    pool: List[str] = []
    for w in wins:
        pool.extend(extract_isos_from_text(w, prefer_dmy=prefer_dmy))
    pool = sorted(set(pool))
    if not pool:
        return None
    return pool[0] if prefer == "earliest" else pool[-1]

def pick_best_period_near_keywords(
    ocr_text: str,
    keywords: List[str],
    prefer_dmy: bool,
    min_days: int = 10,
    max_days: int = 400
) -> Tuple[Optional[str], Optional[str]]:
    wins = windows_around_keywords(ocr_text, keywords)
    isos: List[str] = []
    for w in wins:
        isos.extend(extract_isos_from_text(w, prefer_dmy=prefer_dmy))
    isos = sorted(set(isos))

    if len(isos) < 2:
        return (isos[0], None) if isos else (None, None)

    best: Optional[Tuple[int, str, str]] = None
    for i in range(len(isos)):
        for j in range(i + 1, len(isos)):
            a = _parse_iso(isos[i]); b = _parse_iso(isos[j])
            if not a or not b:
                continue
            delta = (b - a).days
            if min_days <= delta <= max_days:
                cand = (delta, isos[i], isos[j])
                if best is None or cand[0] > best[0]:
                    best = cand

    if best:
        return best[1], best[2]
    return isos[0], isos[1]

# -----------------------------
# LOCALE PREFERENCE (no hardcoding output)
# -----------------------------
def prefer_dmy_for_doc(category: str, subtype: str, ocr_text: str) -> bool:
    t = (ocr_text or "").lower()
    c = (category or "").lower()

    # UK signals
    if any(k in t for k in ["dvla", "thames water", "edf", "kt", "united kingdom", "uk"]):
        return True

    # receipts often US templates
    if c == "receipt" and ("$" in (ocr_text or "") or "sales receipt" in t):
        return False

    # default to DMY in your environment
    return True

# -----------------------------
# CATEGORY + SUBTYPE
# -----------------------------
def is_passport_text(ocr_text: str) -> bool:
    t = (ocr_text or "").lower()
    return ("passport" in t) or ("p<" in t) or ("nationality" in t and "place of birth" in t)

def infer_category_from_ocr(ocr_text: str, fallback: str = "other") -> str:
    t = (ocr_text or "").lower()

    # 0) Low-signal guard: avoid forced misclassification
    if is_low_signal_unstructured(ocr_text):
        return fallback if fallback else "other"

    # 1) identity (strong anchors)
    if _contains_any(t, ["passport", "p<", "driving licence", "driving license", "nationality", "date of birth", "dvla"]):
        return "identity"

    # 2) insurance (strong anchors)
    if _contains_any(t, ["certificate of insurance", "policy schedule", "insurance", "insured", "premium", "policy number"]):
        return "insurance"

    # 3) finance (strong anchors)
    if _contains_any(t, ["account statement", "statement period", "opening balance", "closing balance", "transactions", "balance brought forward"]):
        return "finance"

    # 4) bills (require stronger evidence than a single "bill")
    bill_signals = ["amount due", "due date", "meter reading", "kwh", "direct debit", "pay by", "invoice number", "account number"]
    bill_brands = ["thames water", "edf", "british gas", "ovo", "octopus", "eon", "scottish power"]
    if _count_hits(t, bill_signals) >= 2 or _count_hits(t, bill_brands) >= 1:
        return "bill"

    # 5) receipt (require multiple signals)
    receipt_signals = ["receipt", "vat receipt", "sales receipt", "total", "subtotal", "amount paid", "card payment", "cash", "change", "tax", "vat"]
    # Strong phrase = immediate receipt
    if "vat receipt" in t or "sales receipt" in t:
        return "receipt"
    # Otherwise require at least 2 signals
    if _count_hits(t, receipt_signals) >= 2:
        return "receipt"

    # 6) medical (strong anchors)
    if _contains_any(t, ["medical report", "patient", "diagnosis", "treatment", "doctor", "dr.", "hospital", "clinic", "cardiology", "prescription"]):
        return "medical"

    # 7) appointment (moderate anchors)
    if _contains_any(t, ["appointment", "scheduled", "attend", "visit", "booking"]):
        return "appointment"

    return fallback if fallback else "other"

def detect_ocr_kind(ocr_text: str) -> str:
    """
    Returns: "structured" or "unstructured"
    Goal: if it's clearly a known doc-template => structured (rules).
          if it's mixed/free text/code/web/slide => unstructured (LLM-full).
    """
    t = (ocr_text or "").strip()
    low = t.lower()

    if not t:
        return "unstructured"

    # Strong anchors => treat as structured even if messy
    strong_structured_anchors = [
        "statement period", "opening balance", "closing balance", "account statement",
        "due date", "amount due", "invoice", "meter reading", "direct debit",
        "policy schedule", "certificate of insurance", "insured", "premium",
        "date of birth", "nationality", "dvla"
    ]
    if "p<" in low:  # passport MRZ
        return "structured"
    if any(a in low for a in strong_structured_anchors):
        return "structured"

    # Signals for unstructured / mixed content
    url_count = low.count("http") + low.count("www.")
    codeish = (
        low.count("{") + low.count("}") +
        low.count("def ") + low.count("class ") +
        low.count("=>") + low.count("==") +
        low.count("import ")
    )
    bullet_count = _count_regex(r"(^|\n)\s*[-•*]\s+", t)
    sentence_like = _count_regex(r"\b[A-Za-z]{3,}\b", t) / max(1, len(t.split()))
    colon_count = t.count(":")

    # Dates/currency often indicate structured docs; lack suggests unstructured
    date_like = len(extract_date_strings(t))
    currency_like = (t.count("£") + t.count("$") + t.count("€") + _count_regex(r"\b\d+\.\d{2}\b", t))

    # Heuristic score
    unstructured_score = 0.0
    if url_count >= 1:
        unstructured_score += 0.8
    if codeish >= 6:
        unstructured_score += 0.8
    if bullet_count >= 3:
        unstructured_score += 0.5
    if colon_count < 2:
        unstructured_score += 0.3
    if date_like == 0 and currency_like == 0:
        unstructured_score += 0.5

    # sentence_like tends to be higher in prose; structured forms have more labels/numbers
    if sentence_like > 0.35:
        unstructured_score += 0.4

    return "unstructured" if unstructured_score >= UNSTRUCTURED_SCORE_THRESHOLD else "structured"

def is_low_signal_unstructured(ocr_text: str) -> bool:
    t = (ocr_text or "").strip()
    if not t:
        return True

    low = t.lower()

    # Strong anchors that indicate a real document type
    strong_anchors = [
        "passport", "p<", "dvla", "driving licence", "driving license",
        "account statement", "statement period", "opening balance", "closing balance",
        "certificate of insurance", "policy", "insured", "premium",
        "amount due", "due date", "meter reading", "kwh", "invoice", "bill",
        "medical report", "diagnosis", "prescription", "hospital", "clinic",
        "appointment", "booking", "scheduled"
    ]

    if any(a in low for a in strong_anchors):
        return False

    # Heuristics for "note-like" / low structure
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) <= 3 and len(t) < 120:
        return True

    # If it has almost no digits, it's often notes/chat text
    digit_ratio = sum(ch.isdigit() for ch in t) / max(1, len(t))
    if digit_ratio < 0.01:
        return True

    return False

def _count_hits(text: str, needles: list[str]) -> int:
    low = (text or "").lower()
    return sum(1 for n in needles if n in low)

def is_plausible_passport_date(iso: str) -> bool:
    dt = _parse_iso(iso)
    if not dt:
        return False
    # Passport issue/expiry dates should be modern. Adjust if needed.
    return date(1990, 1, 1) <= dt <= date.today().replace(year=date.today().year + 15)

def normalize_subtype(category: str, ocr_text: str) -> str:
    t = (ocr_text or "").lower()
    t_compact = re.sub(r"[^a-z0-9]+", "", t)  # remove spaces/punct
    c = (category or "other").lower()

    if c == "finance":
        if "credit card" in t or "creditcard" in t:
            return "CreditCard"
        return "Bank statement"

    if c == "identity":
        if is_passport_text(ocr_text):
            return "Passport"

        # catch DVLA even if OCR breaks spacing/punctuation
        if "dvla" in t or "dvla" in t_compact:
            return "Driving Licence"

        if "driving licence" in t or "driving license" in t:
            return "Driving Licence"

        return "Identity"

    if c == "insurance":
        if any(k in t for k in ["car", "vehicle", "motor", "private car"]):
            return "Car Insurance"
        return "Insurance"

    if c == "bill":
        if "water" in t:
            return "Water Bill"
        if any(k in t for k in ["energy", "electricity", "gas", "kwh"]):
            return "Energy Bill"
        return "Utility Bill"

    if c == "receipt":
        return "Receipt"

    if c == "medical":
        return "Medical Report"

    if c == "appointment":
        return "Appointment"

    return "Document"

# -----------------------------
# TAGS (generic, non-PII)
# -----------------------------
def tags_for(category: str) -> List[str]:
    c = (category or "other").lower()
    if c == "finance":
        return ["finance", "statement", "transactions", "statement period", "pdf"]
    if c == "identity":
        return ["identity", "verification", "issued", "validity", "pdf"]
    if c == "insurance":
        return ["insurance", "policy", "coverage", "certificate", "validity"]
    if c == "bill":
        return ["bill", "utilities", "charges", "billing period", "payment"]
    if c == "receipt":
        return ["receipt", "purchase", "payment", "transaction", "pdf"]
    if c == "medical":
        return ["medical", "report", "patient", "diagnosis", "pdf"]
    if c == "appointment":
        return ["appointment", "schedule", "visit", "time", "pdf"]
    return ["record", "file", "general", "notes", "pdf"]

def build_key_date(type_name: str, raw: str, iso: str, confidence: float):
    return {
        "type": type_name,
        "date_text_raw": raw,
        "date_iso": iso,
        "timezone_used": TIMEZONE_DEFAULT,
        "confidence": clamp_confidence(confidence),
    }


def extract_key_dates(category: str, subtype: str, ocr_text: str, prefer_dmy: bool) -> List[Dict[str, Any]]:
    """
    Rule-based key date extraction.
    Returns a list of key_date dicts with allowed types only.
    """
    t = ocr_text or ""
    out: List[Dict[str, Any]] = []

    # -------------------------
    # Helpers (local to function)
    # -------------------------
    def get_all_isos() -> List[str]:
        return extract_isos_from_text(t, prefer_dmy=prefer_dmy)

    def is_plausible_iso_local(iso: str) -> bool:
        d = _parse_iso(iso)
        if not d:
            return False
        if d.year < 1900:
            return False
        if d.year > (date.today().year + 10):  # allow a bit further for IDs
            return False
        return True

    def find_near_keywords(keywords: List[str], prefer: str) -> Optional[str]:
        wins = windows_around_keywords(t, keywords)
        cands: List[str] = []
        for w in wins:
            cands.extend(extract_isos_from_text(w, prefer_dmy=prefer_dmy))
        cands = sorted(set(cands))
        if not cands:
            return None
        return cands[0] if prefer == "earliest" else cands[-1]

    # =========================================================
    # 1) BANK STATEMENT
    # =========================================================
    if category == "finance" and (subtype or "").lower() == "bank statement":
        s_iso, e_iso = pick_best_period_near_keywords(
            t,
            keywords=[
                "statement period", "for the period", "period", "from", "to",
                "statement date", "date range", "covering", "transactions from"
            ],
            prefer_dmy=prefer_dmy,
            min_days=15,
            max_days=400,
        )

        # fallback: take earliest/latest if it looks like a statement span
        if not s_iso or not e_iso:
            isos = get_all_isos()
            if len(isos) >= 2:
                a = _parse_iso(isos[0])
                b = _parse_iso(isos[-1])
                if a and b and 15 <= (b - a).days <= 400:
                    s_iso, e_iso = isos[0], isos[-1]

        if s_iso and is_plausible_iso_local(s_iso):
            out.append(build_key_date("statement_start", s_iso, s_iso, 0.9))
        if e_iso and is_plausible_iso_local(e_iso):
            out.append(build_key_date("statement_end", e_iso, e_iso, 0.9))

        return out

    # =========================================================
    # 2) PASSPORT (issue + expiry; safe fallbacks)
    # =========================================================
    if category == "identity" and (subtype or "").lower() == "passport":
        issue: Optional[str] = None
        expiry: Optional[str] = None
        dob_iso: Optional[str] = None

        # labelled fields (strongest)
        issue = find_near_keywords(["date of issue", "issued on", "issue date"], "earliest")
        expiry = find_near_keywords(["date of expiry", "expiry date", "expires", "valid until", "valid upto"], "latest")
        dob_iso = find_near_keywords(["date of birth", "dob", "birth"], "earliest")

        # fallback from all dates: remove DOB and pick plausible passport validity dates
        if (not issue) or (not expiry):
            isos = get_all_isos()

            if dob_iso:
                isos = [i for i in isos if i != dob_iso]

            isos = [i for i in isos if is_plausible_passport_date(i)]
            isos = sorted(set(isos))

            if len(isos) == 1:
                # safest assumption for 1 date on passport front is usually expiry
                expiry = expiry or isos[0]
            elif len(isos) >= 2:
                issue = issue or isos[0]
                expiry = expiry or isos[-1]

        if issue and is_plausible_passport_date(issue):
            out.append(build_key_date("issue", issue, issue, 0.9))
        if expiry and is_plausible_passport_date(expiry):
            out.append(build_key_date("expiry", expiry, expiry, 0.9))

        return out

    # =========================================================
    # 3) DRIVING LICENCE (fixed init + DVLA 4a/4b)
    # =========================================================
    if category == "identity" and "driving" in (subtype or "").lower():
        issue: Optional[str] = None
        expiry: Optional[str] = None

        # labelled extraction
        issue = find_near_keywords(["date of issue", "issued on", "valid from"], "earliest")
        expiry = find_near_keywords(["date of expiry", "valid to", "until", "expires"], "latest")

        # DVLA cards: fields 4a / 4b (handle "4a", "4 a", "4A.")
        if not issue:
            m = re.search(
                r"\b4\s*a\b\.?[:\s\-]*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4})",
                t,
                re.I
            )
            if m:
                issue = parse_date_text_to_iso(m.group(1), prefer_dmy=prefer_dmy)

        if not expiry:
            m = re.search(
                r"\b4\s*b\b\.?[:\s\-]*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{2,4})",
                t,
                re.I
            )
            if m:
                expiry = parse_date_text_to_iso(m.group(1), prefer_dmy=prefer_dmy)

        # fallback: if still missing, use earliest/latest if it looks like multi-year validity
        if not issue or not expiry:
            isos = get_all_isos()
            if len(isos) >= 2:
                issue_candidate = isos[0]
                expiry_candidate = isos[-1]
                a = _parse_iso(issue_candidate)
                b = _parse_iso(expiry_candidate)
                if a and b and (b - a).days >= 365:
                    issue = issue or issue_candidate
                    expiry = expiry or expiry_candidate

        if issue and is_plausible_iso_local(issue):
            out.append(build_key_date("issue", issue, issue, 0.9))
        if expiry and is_plausible_iso_local(expiry):
            out.append(build_key_date("expiry", expiry, expiry, 0.9))

        return out

    # =========================================================
    # 4) INSURANCE (policy_start / policy_end)
    # =========================================================
    if category == "insurance":
        start: Optional[str] = None
        end: Optional[str] = None

        start = find_near_keywords(["policy period", "valid from", "effective from", "start date"], "earliest")
        end = find_near_keywords(["policy period", "valid to", "expires", "until", "end date"], "latest")

        if not start or not end:
            isos = get_all_isos()
            if len(isos) >= 2:
                start_candidate = isos[0]
                end_candidate = isos[-1]
                a = _parse_iso(start_candidate)
                b = _parse_iso(end_candidate)
                if a and b and 30 <= (b - a).days <= 400:
                    start = start or start_candidate
                    end = end or end_candidate

        if start and is_plausible_iso_local(start):
            out.append(build_key_date("policy_start", start, start, 0.9))
        if end and is_plausible_iso_local(end):
            out.append(build_key_date("policy_end", end, end, 0.9))

        return out

    # =========================================================
    # 5) BILL (due date)
    # =========================================================
    if category == "bill":
        due: Optional[str] = None

        due = find_near_keywords(
            ["due date", "payment due", "pay by", "amount due by", "direct debit on", "will be collected on"],
            "earliest",
        )

        if not due:
            isos = get_all_isos()
            if isos:
                due = isos[-1]  # often the latest date is due/collection date

        if due and is_plausible_iso_local(due):
            out.append(build_key_date("due", due, due, 0.9))

        return out

    # =========================================================
    # 6) MEDICAL (report_date)
    # =========================================================
    if category == "medical":
        report: Optional[str] = None

        # try labelled contexts first
        report = find_near_keywords(
            ["report date", "date of report", "issued", "evaluation", "visit date", "dated"],
            "latest"
        )

        if not report:
            # fallback: pick latest plausible date from whole doc
            isos = [i for i in get_all_isos() if is_plausible_iso_local(i)]
            if isos:
                report = isos[-1]

        if report and is_plausible_iso_local(report):
            out.append(build_key_date("report_date", report, report, 0.85))

        return out

    # =========================================================
    # 7) APPOINTMENT (appointment date)
    # =========================================================
    if category == "appointment":
        appt: Optional[str] = None

        appt = find_near_keywords(["appointment", "scheduled", "visit", "booking"], "earliest")

        if not appt:
            isos = [i for i in get_all_isos() if is_plausible_iso_local(i)]
            if isos:
                appt = isos[0]

        if appt and is_plausible_iso_local(appt):
            out.append(build_key_date("appointment", appt, appt, 0.85))

        return out

    # default
    return out

# -----------------------------
# TITLE + SUMMARY (date-driven, no file-specific hardcoding)
# -----------------------------
def make_titles_and_summaries(category: str, subtype: str, key_dates: List[Dict[str, Any]], ocr_text: str) -> Tuple[str, str]:
    c = (category or "other").lower()
    s = subtype or "Document"

    def get_iso(t: str) -> Optional[str]:
        for d in key_dates:
            if d.get("type") == t and d.get("date_iso"):
                return d["date_iso"]
        return None

    # ===============================
    # BANK STATEMENT
    # ===============================
    if c == "finance" and s.lower() == "bank statement":
        st = get_iso("statement_start")
        en = get_iso("statement_end")

        if st:
            title = f"Bank statement {fmt_title_date_from_iso(st)}"
        else:
            title = "Bank statement Undated"

        if st and en:
            ms, me = fmt_mon_year(st), fmt_mon_year(en)
            if ms and me:
                summary = f"Bank statement for the period {ms} to {me}."
            else:
                summary = f"Bank statement for the period {st} to {en}."
        else:
            summary = "Bank statement."

        return title, summary[:SUMMARY_MAX_LEN]

    # ===============================
    # IDENTITY
    # ===============================
    if c == "identity":
        issue = get_iso("issue")
        if issue:
            title = f"{s} {fmt_title_date_from_iso(issue)}"
        else:
            title = f"{s} Undated"

        summary = f"{s} document."
        return title, summary[:SUMMARY_MAX_LEN]

    # ===============================
    # INSURANCE
    # ===============================
    if c == "insurance":
        start = get_iso("policy_start")
        if start:
            title = f"{s} {fmt_title_date_from_iso(start)}"
        else:
            title = f"{s} Undated"

        summary = f"{s} document."
        return title, summary[:SUMMARY_MAX_LEN]

    # ===============================
    # BILL
    # ===============================
    if c == "bill":
        due = get_iso("due")
        if due:
            title = f"{s} {fmt_title_date_from_iso(due)}"
        else:
            title = f"{s} Undated"

        summary = f"{s} document."
        return title, summary[:SUMMARY_MAX_LEN]

    # ===============================
    # MEDICAL
    # ===============================
    if c == "medical":
        rep = get_iso("report_date")
        if rep:
            title = f"{s} {fmt_title_date_from_iso(rep)}"
        else:
            title = f"{s} Undated"

        summary = f"{s} document."
        return title, summary[:SUMMARY_MAX_LEN]

    # ===============================
    # APPOINTMENT
    # ===============================
    if c == "appointment":
        appt = get_iso("appointment")
        if appt:
            title = f"{s} {fmt_title_date_from_iso(appt)}"
        else:
            title = f"{s} Undated"

        summary = f"{s} document."
        return title, summary[:SUMMARY_MAX_LEN]

    # ===============================
    # FALLBACK
    # ===============================
    return f"{s} Undated", f"{s} document."[:SUMMARY_MAX_LEN]

# -----------------------------
# ACTION SUGGESTION (uses key_dates)
# -----------------------------
def pick_action(category: str, subtype: str, key_dates: List[Dict[str, Any]]) -> str:
    c = (category or "other").lower()
    s = (subtype or "").lower()
    today = today_utc_local()

    def get_dt(t: str) -> Optional[date]:
        for d in key_dates:
            if d.get("type") == t and d.get("date_iso"):
                return _parse_iso(d["date_iso"])
        return None

    if c == "receipt":
        return "file"

    if c == "appointment":
        return "attend" if get_dt("appointment") else "review"

    if c == "bill":
        # if due exists, downstream can "pay"
        return "pay" if get_dt("due") else "review"

    if c == "identity":
        exp = get_dt("expiry")
        if exp and (exp - today).days <= RENEW_SOON_DAYS_ID:
            return "renew"
        return "review"

    if c == "insurance":
        end = get_dt("policy_end")
        if end and (end - today).days <= RENEW_SOON_DAYS_INS:
            return "renew"
        return "review"

    if c in ("finance", "medical"):
        return "review"

    return "file"

def clean_ocr_text_for_subject(ocr_text: str) -> str:
    """
    Removes OCR confidence fragments and JSON-like noise.
    """
    t = ocr_text or ""

    # remove JSON-like fragments: { text: ..., confidence: ... }
    t = re.sub(r"\{[^}]*confidence[^}]*\}", " ", t, flags=re.IGNORECASE)

    # remove trailing confidence floats like 0.9876 },
    t = re.sub(r"\b\d\.\d{3,}\b\s*\}?,?", " ", t)

    # remove stray braces and commas
    t = re.sub(r"[{}]", " ", t)

    return t


def derive_subject(category: str, subtype: str, ocr_text: str) -> str:
    """
    subject = person name (PII) if present AND ALLOW_PII_SUBJECT enabled.
    otherwise subject = subtype/topic.
    """
    if not ocr_text:
        return subtype or "Document"

    # If PII subject is not allowed, always return non-PII subject
    if not ALLOW_PII_SUBJECT:
        return subtype or "Document"

    t = clean_ocr_text_for_subject(ocr_text)

    c = (category or "").lower()
    s = (subtype or "").lower()

    # -----------------------------
    # Finance: Bank statement
    # -----------------------------
    if c == "finance":
        name = _extract_name_by_labels(t, [
            r"\baccount\s*name\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\baccount\s*holder\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\bcustomer\s*name\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\bname\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
        ])
        if name:
            return name
        return subtype or "Document"

    # -----------------------------
    # Identity: Passport
    # -----------------------------
    if c == "identity" and "passport" in s:
        # best: MRZ
        name = _extract_name_from_mrz(t.upper())
        if name:
            return name

        # fallback: labelled
        name = _extract_name_by_labels(t, [
            r"\bsurname\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\bgiven\s*name[s]?\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\bname\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
        ])
        if name:
            return name
        return subtype or "Document"

    # -----------------------------
    # Identity: Driving Licence (UK)
    # -----------------------------
    if c == "identity" and "driving" in s:
        # DVLA cards often have "Surname" and "Forenames"
        sur = _extract_name_by_labels(t, [r"\bsurname\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{1,80})"])
        fore = _extract_name_by_labels(t, [r"\bforename[s]?\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{1,80})"])

        if sur and fore:
            full = _normalize_person_name(f"{fore} {sur}")
            if full:
                return full

        # fallback: one "Name:"
        name = _extract_name_by_labels(t, [
            r"\bname\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
        ])
        if name:
            return name

        # fallback: two consecutive uppercase-ish lines (some OCR layouts)
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        for i in range(len(lines) - 1):
            l1, l2 = lines[i], lines[i + 1]
            if l1.isupper() and l2.isupper():
                cand = _normalize_person_name((l1 + " " + l2).title())
                if cand:
                    return cand

        return subtype or "Document"

    # -----------------------------
    # Medical
    # -----------------------------
    if c == "medical":
        name = _extract_name_by_labels(t, [
            r"\bpatient\s*name\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\bpatient\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
            r"\bname\b\s*[:\-]\s*([A-Za-z][A-Za-z\s'.-]{2,80})",
        ])
        if name:
            return name
        return subtype or "Document"

    # For other categories, keep it topic-based unless you add specific rules
    return subtype or "Document"

    def clean_person_name(name: str) -> Optional[str]:
        if not name:
            return None
        # Remove junk tokens, keep letters/spaces/hyphen/apostrophe
        name = re.sub(r"[^A-Za-z\s'\-]", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        # Reasonable person-name shape
        parts = name.split()
        if len(parts) < 2 or len(parts) > 5:
            return None
        if any(p.lower() in {"ltd","limited","plc","bank","statement","account","sort","code"} for p in parts):
            return None
        # Titlecase but preserve apostrophes/hyphens
        return " ".join(p.capitalize() for p in parts)

    def pick_first_match(patterns: list[str], search_text: str) -> Optional[str]:
        for pat in patterns:
            m = re.search(pat, search_text, re.I | re.M)
            if m:
                cand = (m.group(1) or "").strip()
                nm = clean_person_name(cand)
                if nm:
                    return nm
        return None

    # ------------------------------------------
    # 1) Finance: Bank statement holder name
    # ------------------------------------------
    if c == "finance" and "bank statement" in s:
        # Common anchors on statements
        patterns = [
            r"\baccount\s*name\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
            r"\bcustomer\s*name\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
            r"\bname\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
            # UK-style salutation line: "Miss Jane Doe"
            r"^\s*(mr|mrs|ms|miss|dr)\.?\s+([A-Za-z][A-Za-z\s'\-]{2,60})\s*$",
        ]

        # Try the first ~40 lines (headers)
        header_text = "\n".join(lines[:40])

        # Special handling for title+name capture (pattern returns 2 groups)
        m = re.search(patterns[-1], header_text, re.I | re.M)
        if m:
            nm = clean_person_name(m.group(2))
            if nm:
                return nm

        nm = pick_first_match(patterns[:-1], header_text)
        if nm:
            return nm

        return subtype or "Bank statement"

    # ------------------------------------------
    # 2) Passport holder name
    # ------------------------------------------
    if c == "identity" and "passport" in s:
        # a) Explicit "Name:" fields
        nm = pick_first_match(
            [
                r"\bname\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
                r"\bsurname\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,40})",
            ],
            "\n".join(lines[:60])
        )
        # If only surname found, still try to find given names
        if nm:
            # If this looks like surname only, try "given name"
            given = pick_first_match(
                [r"\bgiven\s*name(s)?\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})"],
                "\n".join(lines[:80])
            )
            if given:
                full = clean_person_name(given + " " + nm)
                if full:
                    return full
            return nm

        # b) MRZ parsing (P<XXX<SURNAME<<GIVEN<NAMES)
        mrz = re.search(r"\bP<[^<\n]{1,10}<([A-Z<]{3,})", t)
        if mrz:
            raw = mrz.group(1)
            # raw often looks like "SURNAME<<GIVEN<NAMES<..."
            parts = raw.split("<<", 1)
            if len(parts) == 2:
                surname = parts[0].replace("<", " ").strip()
                given = parts[1].replace("<", " ").strip()
                full = clean_person_name((given + " " + surname).title())
                if full:
                    return full

        return subtype or "Passport"

    # ------------------------------------------
    # 3) Driving licence holder name
    # ------------------------------------------
    if c == "identity" and "driving" in s:
        # DVLA: often "1. Surname" "2. Given names" (OCR varies)
        block = "\n".join(lines[:80])

        surname = pick_first_match(
            [
                r"\bsurname\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,40})",
                r"^\s*1\.?\s*([A-Za-z][A-Za-z\s'\-]{2,40})\s*$",
            ],
            block
        )
        given = pick_first_match(
            [
                r"\bgiven\s*name(s)?\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
                r"^\s*2\.?\s*([A-Za-z][A-Za-z\s'\-]{2,60})\s*$",
            ],
            block
        )

        if surname and given:
            full = clean_person_name(given + " " + surname)
            if full:
                return full

        # Generic "Name:" fallback
        nm = pick_first_match([r"\bname\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})"], block)
        if nm:
            return nm

        return subtype or "Driving Licence"

    # ------------------------------------------
    # 4) Medical report holder name (optional)
    # ------------------------------------------
    if c == "medical":
        # If you want patient name (PII), anchor it clearly
        nm = pick_first_match(
            [
                r"\bpatient\s*name\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
                r"\bname\b[:\s\-]+([A-Za-z][A-Za-z\s'\-]{2,60})",
            ],
            "\n".join(lines[:60])
        )
        if nm:
            return nm
        return subtype or "Medical Report"

    # Default
    return subtype or "Document"

# -----------------------------
# NORMALIZATION (Schema v1.0)
# -----------------------------
def normalize_to_schema(obj: Dict[str, Any], ocr_text: str) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        obj = {}

    category_model = _lower(obj.get("category")) or "other"
    if category_model not in ALLOWED_CATEGORIES:
        category_model = "other"

    category = infer_category_from_ocr(ocr_text, fallback=category_model)
    if category not in ALLOWED_CATEGORIES:
        category = "other"

    subtype = normalize_subtype(category, ocr_text)
    prefer_dmy = prefer_dmy_for_doc(category, subtype, ocr_text)

    issuer = _safe_str(obj.get("issuer_name")) or derive_issuer(category, subtype, ocr_text)
    subject = derive_subject(category, subtype, ocr_text)

    # Extract key_dates (rules-based)
    key_dates = extract_key_dates(category, subtype, ocr_text, prefer_dmy=prefer_dmy)

    # Safety guard: ensure list
    if not isinstance(key_dates, list):
        key_dates = []

    # Enforce allowed date types + required fields
    key_dates = [
        d for d in key_dates
        if isinstance(d, dict)
        and d.get("type") in ALLOWED_DATE_TYPES
        and d.get("date_iso")
    ]

    document_title, one_line_summary = make_titles_and_summaries(category, subtype, key_dates, ocr_text)

    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "category": category,
        "subtype": subtype,
        "document_title": document_title,
        "issuer_name": issuer,
        "subject": subject,
        "tags": tags_for(category),
        "key_dates": key_dates,
        "one_line_summary": (one_line_summary or "")[:SUMMARY_MAX_LEN],
        "action_suggestion": pick_action(category, subtype, key_dates),
        "confidence_overall": clamp_confidence(obj.get("confidence_overall")),
    }

    return {k: out.get(k) for k in SCHEMA_KEYS}

# -----------------------------
# OPENAI EXTRACTION (minimal)
# -----------------------------
SYSTEM_PROMPT = (
    "Extract minimal metadata from OCR text.\n"
    "Return ONLY JSON with keys: category, issuer_name, confidence_overall.\n"
    "category must be one of: " + ", ".join(sorted(ALLOWED_CATEGORIES)) + "\n"
    "confidence_overall should be 0.2 to 0.95.\n"
    "Do not include any other keys."
)

def extract_metadata(ocr_text: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    # fallback mode
    if not client:
        # category inference will still run in normalize_to_schema, so keep category neutral
        return {"category": "other", "issuer_name": None, "confidence_overall": 0.7}, True, ""

    user_prompt = (
        "OCR TEXT:\n"
        "-----------------\n"
        f"{(ocr_text or '')[:12000]}\n"
        "-----------------\n"
        "Return JSON only."
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        obj = json.loads(content)
        return obj, True, ""
    except Exception as e:
        return None, False, f"OpenAI call failed: {type(e).__name__}: {e}"
UNSTRUCTURED_SYSTEM_PROMPT = (
    "You classify OCR text and produce metadata in strict JSON.\n"
    "Output JSON only.\n"
    "NO PII in tags, subject, title, or summary.\n"
    "\n"
    "Title rules (VERY IMPORTANT):\n"
    "- document_title must be meaningful and topic-based.\n"
    "- Do NOT use 'Document Undated' unless text is unreadable/no topic.\n"
    "- Prefer patterns:\n"
    "  * Handwritten Notes: <topic>\n"
    "  * Presentation Slide: <topic>\n"
    "  * API Documentation: <topic>\n"
    "  * Blog Article: <topic>\n"
    "\n"
    "Tags rules:\n"
    "- tags must be 3–6 items from an allowlist.\n"
    "- tags must be generic (format + topic class), never names/emails/phones.\n"
    "\n"
    "Schema keys:\n"
    "schema_version, category, subtype, subject, document_title, issuer_name, tags, key_dates, one_line_summary, action_suggestion, confidence_overall\n"
)

def _json_example_schema() -> str:
    # Helps the model format correctly
    return json.dumps({
        "schema_version": "1.0",
        "category": "other",
        "subtype": "Document",
        "subject": None,
        "document_title": "Document Undated",
        "issuer_name": None,
        "tags": ["unstructured", "ocr", "text"],
        "key_dates": [],
        "one_line_summary": "General document text.",
        "action_suggestion": "file",
        "confidence_overall": 0.65
    }, indent=2)

# -----------------------------
# RETRY
# -----------------------------
def extract_with_retry(name: str, ocr_text: str, max_retries: int = 2) -> Tuple[Optional[Dict[str, Any]], int, Optional[str]]:
    last_err = None

    kind = detect_ocr_kind(ocr_text)
    # print(f"[debug] kind={kind}")  # optional

    for attempt in range(max_retries + 1):

        # -------------------------
        # STRUCTURED: rules-first
        # -------------------------
        if kind == "structured":
            obj, ok, err = extract_metadata(ocr_text)  # your existing minimal GPT call
            if not ok or not isinstance(obj, dict):
                last_err = err or "unknown extraction error"
                continue

            # Your existing rule normalization (rules extract dates/actions)
            out = normalize_to_schema(obj, ocr_text=ocr_text)
            return out, attempt, None

        # -------------------------
        # UNSTRUCTURED: GPT-full
        # -------------------------
        else:
            obj, ok, err = extract_unstructured_full_schema_llm(ocr_text)
            if not ok or not isinstance(obj, dict):
                last_err = err or "unknown unstructured extraction error"
                continue

            out = sanitize_llm_output_unstructured(obj, ocr_text)
            return out, attempt, None

    return None, max_retries, last_err

def extract_unstructured_full_schema_llm(ocr_text: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    if not client:
        return None, False, "LLM client not configured"

    safe_text = scrub_obvious_pii(ocr_text or "")
    safe_text = _truncate_for_llm(safe_text, MAX_OCR_CHARS_TO_LLM)

    user_prompt = (
        "OCR TEXT:\n"
        "-----------------\n"
        f"{safe_text}\n"
        "-----------------\n"
        "Return JSON matching this example structure (values can differ):\n"
        f"{_json_example_schema()}\n"
        "Constraints:\n"
        f"- category must be one of: {sorted(ALLOWED_CATEGORIES)}\n"
        f"- action_suggestion must be one of: {sorted(ALLOWED_ACTIONS)}\n"
        f"- key_dates[].type must be one of: {sorted(ALLOWED_DATE_TYPES)}\n"
        "- key_dates[].date_iso must be YYYY-MM-DD\n"
        "- tags must be generic and non-PII\n"
        "- If missing, use null or []\n"
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.0,  # deterministic
            messages=[
                {"role": "system", "content": UNSTRUCTURED_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        obj = json.loads(resp.choices[0].message.content)
        return obj, True, ""
    except Exception as e:
        return None, False, f"OpenAI unstructured call failed: {type(e).__name__}: {e}"

_STOPWORDS = set("""
a an the and or of to in for on with without from by as is are was were be been being
this that these those it its at into over under about between within
""".split())

def is_plausible_iso(iso: str) -> bool:
    d = _parse_iso(iso)
    if not d:
        return False
    if d.year < 1900:
        return False
    if d.year > (date.today().year + 5):
        return False
    return True


def _looks_like_ppt(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in ["agenda", "slide", "presentation", "speaker notes"]) or _count_regex(r"\n\s*\d+\s*/\s*\d+\b", text) > 0

def _looks_like_handwritten(text: str) -> bool:
    # if your OCR includes markers; otherwise rely on your file hint/tag
    low = (text or "").lower()
    return "handwritten" in low or _count_regex(r"\b(illegible|unclear)\b", low) > 0

def _extract_topic_keywords(text: str, max_words: int = 6) -> list[str]:
    t = scrub_obvious_pii(text or "")
    t = re.sub(r"[^A-Za-z0-9\s]", " ", t)
    words = [w.lower() for w in t.split() if len(w) >= 4 and w.lower() not in _STOPWORDS]

    # drop number-heavy tokens (avoid IDs)
    words = [w for w in words if not re.search(r"\d{3,}", w)]

    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    # sort by frequency then length
    ranked = sorted(freq.items(), key=lambda x: (x[1], len(x[0])), reverse=True)
    return [w for w, _ in ranked[:max_words]]

def _fallback_title(kind_hint: str, text: str) -> str:
    kws = _extract_topic_keywords(text, max_words=6)
    topic = " ".join(kws).title() if kws else None

    if kind_hint == "ppt":
        return f"Presentation Slide: {topic}" if topic else "Presentation Slide"
    if kind_hint == "handwritten":
        return f"Handwritten Notes: {topic}" if topic else "Handwritten Notes"
    if kind_hint == "api":
        return f"API Documentation: {topic}" if topic else "API Documentation"
    if kind_hint == "blog":
        return f"Blog Article: {topic}" if topic else "Blog Article"
    return f"Notes: {topic}" if topic else "General Notes"

def _sanitize_tags(tags: Any) -> List[str]:
    if not isinstance(tags, list):
        return ["unstructured", "ocr", "text"]
    out = []
    for x in tags:
        s = _safe_str(x)
        if not s:
            continue
        s_low = s.lower().strip()

        # PII-ish tag filters
        if "@" in s_low:
            continue
        if _count_regex(r"\d{4,}", s_low) > 0:
            continue
        if len(s_low.split()) > 2:
            continue

        if s_low in ALLOWED_TAGS:
            out.append(s_low)

    # ensure defaults
    if not out:
        out = ["unstructured", "ocr", "text"]
    # de-dup
    dedup = []
    seen = set()
    for t in out:
        if t not in seen:
            seen.add(t)
            dedup.append(t)
    return dedup[:8]

def _sanitize_key_dates(key_dates: Any) -> List[Dict[str, Any]]:
    if not isinstance(key_dates, list):
        return []
    out = []
    for d in key_dates:
        if not isinstance(d, dict):
            continue
        typ = _safe_str(d.get("type"))
        iso = _safe_str(d.get("date_iso"))
        raw = _safe_str(d.get("date_text_raw")) or iso
        conf = clamp_confidence(d.get("confidence", 0.7))

        if not typ or typ not in ALLOWED_DATE_TYPES:
            continue
        if not iso:
            continue
        if not _parse_iso(iso):
            continue
        if not is_plausible_iso(iso):
            continue

        out.append({
            "type": typ,
            "date_text_raw": raw,
            "date_iso": iso,
            "timezone_used": TIMEZONE_DEFAULT,
            "confidence": conf
        })
    return out

def sanitize_llm_output_unstructured(obj: Dict[str, Any], ocr_text: str) -> Dict[str, Any]:
    # category
    category = _lower(obj.get("category")) or "other"
    if category not in ALLOWED_CATEGORIES:
        category = "other"

    subtype = _safe_str(obj.get("subtype")) or "Document"
    issuer = _safe_str(obj.get("issuer_name"))
    subject = _safe_str(obj.get("subject"))

    confidence = clamp_confidence(obj.get("confidence_overall"))

    action = _lower(obj.get("action_suggestion")) or "file"
    if action not in ALLOWED_ACTIONS:
        action = "file"

    key_dates = _sanitize_key_dates(obj.get("key_dates"))

    # ---- tags ----
    tags = _sanitize_tags(obj.get("tags"))
    if tags == ["unstructured", "ocr", "text"] or len(tags) < 3:
        hint_tags: List[str] = []
        if _looks_like_ppt(ocr_text):
            hint_tags += ["presentation", "slide", "ppt"]
        if _looks_like_handwritten(ocr_text):
            hint_tags += ["handwritten", "notes"]

        tags = _sanitize_tags(list(dict.fromkeys(tags + hint_tags)))

    # ---- summary ----
    summary = _safe_str(obj.get("one_line_summary")) or f"{subtype} document."
    summary = summary[:SUMMARY_MAX_LEN]

    # ---- title ----
    title = _safe_str(obj.get("document_title")) or ""
    generic_titles = {"document undated", "document", "untitled", "general document"}

    if title.strip().lower() in generic_titles or len(title.strip()) < 8:
        hint = "ppt" if _looks_like_ppt(ocr_text) else "handwritten" if _looks_like_handwritten(ocr_text) else "note"
        title = _fallback_title(hint, ocr_text)

    title = (title or f"{subtype} Undated")[:120]

    out = {
        "schema_version": SCHEMA_VERSION,
        "category": category,
        "subtype": subtype[:60],
        "subject": subject[:140] if subject else None,
        "document_title": title,
        "issuer_name": issuer,
        "tags": tags,
        "key_dates": key_dates,
        "one_line_summary": summary,
        "action_suggestion": action,
        "confidence_overall": confidence,
    }
    return {k: out.get(k) for k in SCHEMA_KEYS}

# -----------------------------
# LOAD OCR FILES
# -----------------------------
def load_ocr_texts(folder: str) -> Dict[str, str]:
    files = [fn for fn in os.listdir(folder) if fn.lower().endswith(".txt")]
    files.sort()
    data: Dict[str, str] = {}
    for fn in files:
        path = os.path.join(folder, fn)
        stem = os.path.splitext(fn)[0]
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            data[stem] = f.read()
    return data

# -----------------------------
# RUN ALL
# -----------------------------
def run_all(folder: str, max_retries: int = 2) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, str]]:
    ocr_map = load_ocr_texts(folder)
    print(f"Loaded: {len(ocr_map)} files")
    print(f"Keys: {list(ocr_map.keys())}")

    results: Dict[str, Any] = {}
    attempts: Dict[str, int] = {}
    failures: Dict[str, str] = {}

    for name, text in ocr_map.items():
        out, used, err = extract_with_retry(name, text, max_retries=max_retries)
        attempts[name] = used
        if err:
            failures[name] = err
        results[name] = out

    return results, attempts, failures

def pretty_print_run(results: Dict[str, Any], attempts: Dict[str, int], failures: Dict[str, str]) -> None:
    for name in results.keys():
        print(f"\n===== {name} =====")
        ok = (name not in failures) and isinstance(results[name], dict)
        print(f"Success: {ok}")
        print(f"Attempts used: {attempts.get(name, 0)}")
        if not ok:
            print(f"Error: {failures.get(name)}")
        else:
            print(json.dumps(results[name], indent=2))

    print("\n--- Summary ---")
    print("Attempts:", attempts)
    print("Failures:", failures)

# ============================================================
# EXECUTE
# ============================================================
if __name__ == "__main__":
    OCR_FOLDER = os.environ.get("OCR_FOLDER", "/content")
    results, attempts, failures = run_all(OCR_FOLDER, max_retries=MAX_RETRIES)
    pretty_print_run(results, attempts, failures)
