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
    m = re.fullmatch(
        r"(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{2}|\d{4})",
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

    # identity
    if _contains_any(t, ["passport", "driving licence", "driving license", "nationality", "date of birth", "dvla"]):
        return "identity"

    # insurance
    if _contains_any(t, ["certificate of insurance", "policy schedule", "insurance", "insured", "premium"]):
        return "insurance"

    # finance
    if _contains_any(t, ["account statement", "statement period", "opening balance", "closing balance", "transactions"]):
        return "finance"

    # bills
    if _contains_any(t, ["amount due", "due date", "bill", "kwh", "meter reading", "direct debit", "thames water", "edf"]):
        return "bill"

    # receipt
    if _contains_any(t, ["receipt", "total paid", "vat receipt", "sales receipt"]):
        return "receipt"

    # medical (FIX)
    if _contains_any(t, ["medical report", "patient", "diagnosis", "treatment", "doctor", "dr.", "hospital", "clinic", "cardiology", "prescription"]):
        return "medical"

    # appointment (optional)
    if _contains_any(t, ["appointment", "scheduled", "attend", "visit", "booking"]):
        return "appointment"

    return fallback if fallback else "other"

def normalize_subtype(category: str, ocr_text: str) -> str:
    t = (ocr_text or "").lower()
    c = (category or "other").lower()

    if c == "finance":
        if "credit card" in t or "creditcard" in t:
            return "CreditCard"
        return "Bank statement"

    if c == "identity":
        if is_passport_text(ocr_text):
            return "Passport"
        if "driving licence" in t or "driving license" in t or "dvla" in t:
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

    t = ocr_text or ""
    today = date.today()
    out: List[Dict[str, Any]] = []

    def get_all_isos():
        return extract_isos_from_text(t, prefer_dmy=prefer_dmy)

    def find_near_keywords(keywords: List[str], prefer: str):
        wins = windows_around_keywords(t, keywords)
        cands = []
        for w in wins:
            cands.extend(extract_isos_from_text(w, prefer_dmy=prefer_dmy))
        cands = sorted(set(cands))
        if not cands:
            return None
        return cands[0] if prefer == "earliest" else cands[-1]

    # =========================================================
    # 1️⃣ BANK
    # =========================================================
    if category == "finance" and subtype.lower() == "bank statement":
        s_iso, e_iso = pick_best_period_near_keywords(
            t,
            keywords=["statement period", "for the period", "period", "from", "to"],
            prefer_dmy=prefer_dmy,
            min_days=15,
            max_days=400,
        )
        if s_iso:
            out.append(build_key_date("statement_start", s_iso, s_iso, 0.9))
        if e_iso:
            out.append(build_key_date("statement_end", e_iso, e_iso, 0.9))
        return out

    # =========================================================
    # 2️⃣ PASSPORT (FIXED + SAFE)
    # =========================================================
    if category == "identity" and subtype.lower() == "passport":

        issue = find_near_keywords(
            ["date of issue", "issued on", "issue date"], "earliest"
        )
        expiry = find_near_keywords(
            ["date of expiry", "expiry date", "expires", "valid until"], "latest"
        )

        dob_iso = find_near_keywords(
            ["date of birth", "dob", "birth"], "earliest"
        )

        if not issue or not expiry:

            isos = get_all_isos()

            if dob_iso:
                isos = [i for i in isos if i != dob_iso]

            if len(isos) >= 2:

                parsed = [(iso, _parse_iso(iso)) for iso in isos]
                parsed = [(i, d) for i, d in parsed if d]
                parsed.sort(key=lambda x: x[1])

                for i in range(len(parsed)):
                    for j in range(i + 1, len(parsed)):

                        issue_dt = parsed[i][1]
                        expiry_dt = parsed[j][1]
                        validity_years = (expiry_dt - issue_dt).days / 365

                        if 4 <= validity_years <= 15:
                            issue = issue or parsed[i][0]
                            expiry = expiry or parsed[j][0]
                            break

                    if issue and expiry:
                        break

        if issue:
            out.append(build_key_date("issue", issue, issue, 0.9))
        if expiry:
            out.append(build_key_date("expiry", expiry, expiry, 0.9))

        return out

    # =========================================================
    # 3️⃣ DRIVING LICENCE
    # =========================================================
    if category == "identity" and "driving" in subtype.lower():

        issue = find_near_keywords(
            ["date of issue", "issued on", "valid from"], "earliest"
        )
        expiry = find_near_keywords(
            ["date of expiry", "valid to", "until", "expires"], "latest"
        )

        if not issue or not expiry:
            isos = get_all_isos()
            if len(isos) >= 2:
                isos_sorted = sorted(isos)
                issue_candidate = isos_sorted[0]
                expiry_candidate = isos_sorted[-1]

                issue_dt = _parse_iso(issue_candidate)
                expiry_dt = _parse_iso(expiry_candidate)

                if issue_dt and expiry_dt:
                    if (expiry_dt - issue_dt).days >= 365:
                        issue = issue or issue_candidate
                        expiry = expiry or expiry_candidate

        if issue:
            out.append(build_key_date("issue", issue, issue, 0.9))
        if expiry:
            out.append(build_key_date("expiry", expiry, expiry, 0.9))

        return out

    # =========================================================
    # 4️⃣ INSURANCE
    # =========================================================
    if category == "insurance":

        start = find_near_keywords(
            ["policy period", "valid from", "effective from"], "earliest"
        )
        end = find_near_keywords(
            ["policy period", "valid to", "expires", "until"], "latest"
        )

        if not start or not end:
            isos = get_all_isos()
            if len(isos) == 2:
                start_candidate, end_candidate = sorted(isos)
                start_dt = _parse_iso(start_candidate)
                end_dt = _parse_iso(end_candidate)

                if start_dt and end_dt:
                    if 30 <= (end_dt - start_dt).days <= 400:
                        start = start or start_candidate
                        end = end or end_candidate

        if start:
            out.append(build_key_date("policy_start", start, start, 0.9))
        if end:
            out.append(build_key_date("policy_end", end, end, 0.9))

        return out

    # =========================================================
    # 5️⃣ BILL
    # =========================================================
    if category == "bill":

        due = find_near_keywords(
            [
                "due date",
                "payment due",
                "pay by",
                "amount due by",
                "direct debit on",
                "will be collected on",
                "payment will be taken on",
            ],
            "earliest"
        )

        if not due:
            isos = get_all_isos()
            if isos:
                parsed = [(iso, _parse_iso(iso)) for iso in isos]
                parsed = [(i, d) for i, d in parsed if d]
                parsed.sort(key=lambda x: x[1])
                due = parsed[-1][0]

        if due:
            out.append(build_key_date("due", due, due, 0.9))

        return out

    # =========================================================
    # 6️⃣ MEDICAL
    # =========================================================
    if category == "medical":

        report = find_near_keywords(
            ["report date", "issued", "evaluation", "visit"], "latest"
        )

        if not report:
            isos = get_all_isos()
            if isos:
                report = sorted(isos)[-1]

        if report:
            out.append(build_key_date("report_date", report, report, 0.85))

        return out

    # =========================================================
    # 7️⃣ APPOINTMENT
    # =========================================================
    if category == "appointment":

        appt = find_near_keywords(
            ["appointment", "scheduled", "visit"], "earliest"
        )

        if appt:
            out.append(build_key_date("appointment", appt, appt, 0.85))

        return out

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
    if not ocr_text:
        return subtype or "Document"

    lines = [l.strip() for l in ocr_text.splitlines() if l.strip()]
# ----------------------------------------------------
# ISSUER DERIVATION (Production-safe, rule-based)
# ----------------------------------------------------
def derive_issuer(category: str, subtype: str, ocr_text: str) -> Optional[str]:

    if not ocr_text:
        return None

    t = ocr_text.strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    lower_text = t.lower()

    # Helper: clean issuer candidate
    def clean_issuer(line: str) -> str:
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"[^\w\s&.,\-()]", "", line)
        return line.strip()[:120]

    # ------------------------------------------------
    # PASSPORT
    # ------------------------------------------------
    if category == "identity" and subtype.lower() == "passport":
        for line in lines[:20]:
            if "united kingdom" in line.lower():
                return "United Kingdom"
        return None

    # ------------------------------------------------
    # DRIVING LICENCE
    # ------------------------------------------------
    if category == "identity" and "driving" in subtype.lower():
        if "dvla" in lower_text:
            return "DVLA"
        return None

    # ------------------------------------------------
    # BANK STATEMENT
    # ------------------------------------------------
    if category == "finance":
        bank_keywords = [
            "bank", "ltd", "limited", "plc", "natwest",
            "hsbc", "barclays", "lloyds", "santander"
        ]

        for line in lines[:25]:
            l = line.lower()
            if any(k in l for k in bank_keywords):
                # Avoid transaction lines
                if not re.search(r"\d{2}/\d{2}/\d{4}", l):
                    return clean_issuer(line)

        return None

    # ------------------------------------------------
    # INSURANCE
    # ------------------------------------------------
    if category == "insurance":
        for line in lines[:30]:
            l = line.lower()
            if "insurance" in l or "assurance" in l:
                return clean_issuer(line)
        return None

    # ------------------------------------------------
    # BILL (Utility / Energy)
    # ------------------------------------------------
    if category == "bill":
        bill_keywords = [
            "edf", "energy", "thames water",
            "electricity", "water", "gas",
            "customers ltd", "utilities"
        ]

        for line in lines[:40]:
            l = line.lower()
            if any(k in l for k in bill_keywords):
                # Avoid very long noisy paragraphs
                if len(line) < 120:
                    return clean_issuer(line)

        return None

    # ------------------------------------------------
    # MEDICAL
    # ------------------------------------------------
    if category == "medical":
        medical_keywords = [
            "hospital", "clinic", "medical centre",
            "healthcare", "nhs"
        ]

        for line in lines[:30]:
            l = line.lower()
            if any(k in l for k in medical_keywords):
                return clean_issuer(line)

        return None

    # ------------------------------------------------
    # RECEIPT
    # ------------------------------------------------
    if category == "receipt":
        # Merchant usually appears in first few lines
        for line in lines[:15]:
            if 3 <= len(line.split()) <= 6:
                if not re.search(r"\d{2}/\d{2}/\d{4}", line):
                    return clean_issuer(line)
        return None

    # ------------------------------------------------
    # FALLBACK
    # ------------------------------------------------
    return None

    def clean_name(val: str) -> str:
        val = re.sub(r"[^A-Za-z\s]", " ", val)
        val = re.sub(r"\s+", " ", val).strip()
        return val.title()

    # -------------------------
    # 1️⃣ Explicit Name:
    # -------------------------
    for line in lines[:40]:
        match = re.search(r"name:\s*([A-Za-z\s]+)", line, re.I)
        if match:
            cleaned = clean_name(match.group(1))
            if 2 <= len(cleaned.split()) <= 4:
                return cleaned

    # -------------------------
    # 2️⃣ Passport MRZ
    # -------------------------
    mrz_match = re.search(r"P<\w+<<([A-Z<]+)", ocr_text)
    if mrz_match:
        raw = mrz_match.group(1).replace("<", " ").strip()
        cleaned = clean_name(raw)
        if len(cleaned.split()) >= 2:
            return cleaned

    # -------------------------
    # 3️⃣ Two-line uppercase (DL)
    # -------------------------
    for i in range(len(lines) - 1):
        l1, l2 = lines[i], lines[i+1]
        if l1.isupper() and l2.isupper():
            full = clean_name(l1 + " " + l2)
            if 2 <= len(full.split()) <= 4:
                return full

    # -------------------------
    # 4️⃣ Uppercase full-line
    # -------------------------
    for line in lines[:40]:
        if len(line) > 40:
            continue
        if any(x in line.lower() for x in [
            "www", "http", "gst", "account", "reference",
            "vis", "pos", "payment", "amazon", "tesco", "river island"
        ]):
            continue
        if line.isupper() and 2 <= len(line.split()) <= 4:
            return clean_name(line)

    # -------------------------
    # 5️⃣ Mr/Ms pattern
    # -------------------------
    for line in lines[:40]:
        match = re.search(r"\b(MR|MRS|MS|MISS|DR)\.?\s+[A-Za-z]+\s+[A-Za-z]+", line, re.I)
        if match:
            return clean_name(match.group())

    # -------------------------
    # Fallback by category
    # -------------------------
    if category == "insurance":
        return "Policy Holder"

    if category == "bill":
        return "Account Holder"

    if category == "receipt":
        return "Transaction"

    if category == "identity":
        return "Identity Holder"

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

    issuer = _safe_str(obj.get("issuer_name"))
    subject = derive_subject(category, subtype, ocr_text)

    # NEW: extract key_dates for all doc types
    key_dates = extract_key_dates(category, subtype, ocr_text, prefer_dmy=prefer_dmy)

    # enforce allowed date types only
    key_dates = [d for d in key_dates if d.get("type") in ALLOWED_DATE_TYPES and d.get("date_iso")]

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

# -----------------------------
# RETRY
# -----------------------------
def extract_with_retry(name: str, ocr_text: str, max_retries: int = 2) -> Tuple[Optional[Dict[str, Any]], int, Optional[str]]:
    last_err = None
    for attempt in range(max_retries + 1):
        obj, ok, err = extract_metadata(ocr_text)
        if not ok or not isinstance(obj, dict):
            last_err = err or "unknown extraction error"
            continue
        out = normalize_to_schema(obj, ocr_text=ocr_text)
        return out, attempt, None
    return None, max_retries, last_err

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
