import re
from typing import Tuple

def clean_repeated_prediction(text: str, max_repeat: int = 2, ngram_sizes: Tuple[int, ...] = (1, 2, 3)) -> str:
    """
    HẬU XỬ LÝ TỔNG QUÁT (DOMAIN-AGNOSTIC):
    1. Triệt tiêu chuỗi nhị phân rác (001000... hoặc 11111...).
    2. Cắt tỉa mọi chuỗi lặp n-gram (n=1, 2, 3) lặp liên tiếp >= max_repeat lần.
    3. Chuẩn hóa dấu câu: Thay thế dấu '?' cô lập giữa khoảng trắng thành dấu gạch ngang '–'.
    """
    if not text or len(text.strip()) == 0:
        return ""

    # 1. Triệt tiêu chuỗi nhị phân rác
    compact = text.replace(" ", "").strip()
    if len(compact) >= 8:
        binary_like_count = sum(1 for c in compact if c in {'0', '1', '.', '-', 'l', 'I', '|'})
        if binary_like_count / len(compact) > 0.85:
            return ""

    # 2. Cắt tỉa hiện tượng lặp từ vô tận theo cơ chế N-gram tổng quát
    tokens = text.split()
    for n in ngram_sizes:
        i = 0
        while i <= len(tokens) - 2 * n:
            pattern = tokens[i : i + n]
            count = 1
            j = i + n
            while j <= len(tokens) - n and tokens[j : j + n] == pattern:
                count += 1
                j += n
            if count >= max_repeat:
                tokens = tokens[: i + n] + tokens[j:]
            else:
                i += 1
    
    cleaned_text = " ".join(tokens)

    # 3. Chuẩn hóa dấu gạch ngang dài (Em-dash) tổng quát:
    # Do VietOCR map em-dash ngoài từ điển thành ?, khôi phục lại ? cô lập thành –
    cleaned_text = re.sub(r'(\s)\?(\s)', r'\1–\2', cleaned_text)
    cleaned_text = re.sub(r'(\w)\s*\?\s*(\w)', r'\1 – \2', cleaned_text)

    return cleaned_text.strip()


# Tập ký tự hợp lệ mở rộng: Tiếng Việt có dấu, chữ Latin, số, dấu câu thông dụng, ký hiệu code và toán học
_VIET_VALID_CHARS: frozenset = frozenset(
    'aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬ'
    'bBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhH'
    'iIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒ'
    'ổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨ'
    'úÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ'
    '0123456789 \t\n\r'
    '!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    '–—“”‘’…°±×÷≤≥≠²³µ'
)

def viet_char_ratio(text: str) -> float:
    """
    Tính tỷ lệ ký tự hợp lệ tiếng Việt / Latin / toán học / code chuẩn trên tổng số ký tự.
    Dùng để phát hiện trang tài liệu bị lật 180°: Khi lật ngược, VietOCR sinh ra chuỗi ký tự rác
    (Unicode lạ, glyph vô nghĩa) kéo tỷ lệ này giảm mạnh (< 0.70).
    Chi phí: O(n), ~microseconds.
    """
    if not text:
        return 1.0
    stripped = text.strip()
    if not stripped:
        return 1.0
    valid_count = sum(1 for c in stripped if c in _VIET_VALID_CHARS)
    return valid_count / len(stripped)
