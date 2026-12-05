from __future__ import annotations

import re


VIETNAMESE_CHARS = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ]|[áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.I,
)
VIETNAMESE_WORDS = {
    "và",
    "của",
    "cho",
    "không",
    "trong",
    "được",
    "với",
    "này",
    "khi",
    "lỗi",
    "sửa",
}
ENGLISH_WORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "when",
    "fix",
    "error",
    "issue",
}


def detect_natural_language(*texts: str) -> str:
    text = "\n".join(value for value in texts if value).strip()
    if not text:
        return "unknown"
    lowered = text.casefold()
    words = set(re.findall(r"[^\W\d_]+", lowered, flags=re.UNICODE))
    vi = len(words & VIETNAMESE_WORDS) + 2 * len(VIETNAMESE_CHARS.findall(text))
    en = len(words & ENGLISH_WORDS)
    if vi >= 3 and en >= 3:
        return "mixed"
    if vi >= 3:
        return "vi"
    if en >= 2 or re.search(r"[A-Za-z]", text):
        return "en"
    return "other"
