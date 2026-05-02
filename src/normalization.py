import re
import unicodedata
from decimal import Decimal, InvalidOperation

ABSENCE_TOKENS = {"none", "unknown", "немає"}
PERCENT_MARKER_RE = re.compile(
    r"%|\b(percent|percentage|відсоток|відсотки|відсотків|відсоткова|відсоткових)\b",
    flags=re.IGNORECASE,
)
NUMBER_RE = re.compile(r"\d(?:[\d\s\u00A0.,]*\d)?|\d")
ALLOWED_TOKEN_PUNCTUATION = set("+#./-%")

def normalize_claim_value(value: object) -> str:
    text = _normalize_input(value)
    if not text:
        return ""

    if text in ABSENCE_TOKENS:
        return text

    numeric_token = _extract_numeric_token(text)
    if numeric_token:
        normalized_number = _normalize_number_token(numeric_token)
        if normalized_number:
            if _has_percent_marker(text):
                return f"{normalized_number}%"
            if _should_use_numeric_normalization(text):
                return normalized_number

    return _normalize_text_token(text)


def claim_match(predicted: object, expected: object | list[object]) -> bool:
    normalized_prediction = normalize_claim_value(predicted)
    if not normalized_prediction:
        return False

    expected_values = expected if isinstance(expected, list) else [expected]
    for candidate in expected_values:
        normalized_candidate = normalize_claim_value(candidate)
        if normalized_candidate and normalized_candidate == normalized_prediction:
            return True
    return False


def _normalize_input(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = (
        text.replace("’", "'")
        .replace("`", "'")
        .replace("ʼ", "'")
        .replace("‘", "'")
        .replace("‛", "'")
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
    )
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE).strip().lower()
    return text


def _has_percent_marker(text: str) -> bool:
    return bool(PERCENT_MARKER_RE.search(text))


def _extract_numeric_token(text: str) -> str:
    match = NUMBER_RE.search(text)
    if not match:
        return ""
    return match.group(0)


def _should_use_numeric_normalization(text: str) -> bool:
    if re.match(r"^\d", text):
        return True
    return not any(char.isalpha() for char in text)


def _normalize_number_token(token: str) -> str:
    token = token.replace(" ", "").replace("\u00A0", "")
    if not token:
        return ""

    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif token.count(",") == 1 and "." not in token:
        head, tail = token.split(",")
        if len(tail) == 3 and head:
            token = head + tail
        else:
            token = head + "." + tail
    elif token.count(".") == 1 and "," not in token:
        head, tail = token.split(".")
        if len(tail) == 3 and head:
            token = head + tail
    elif token.count(",") > 1 and "." not in token:
        token = token.replace(",", "")
    elif token.count(".") > 1 and "," not in token:
        token = token.replace(".", "")

    try:
        normalized = format(Decimal(token).normalize(), "f")
    except InvalidOperation:
        return ""

    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def _normalize_text_token(text: str) -> str:
    chars: list[str] = []
    for char in text:
        if char.isalnum() or char in ALLOWED_TOKEN_PUNCTUATION:
            chars.append(char)
    normalized = "".join(chars)
    return normalized.strip("._/-")
