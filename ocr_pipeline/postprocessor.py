import re
from typing import Tuple, Optional, Any
import numpy as np

# ==============================================================================
# HẬU XỬ LÝ CHÍNH TẢ & DẤU CÂU PHỔ QUÁT TIẾNG VIỆT (GIAI ĐOẠN 2C)
# ==============================================================================

# Từ khóa cú pháp lập trình & biểu thức để bảo vệ code/URL
_CODE_SYNTAX_KEYWORDS = (
    "def ", "for ", "if ", "elif ", "else:", "while ", "return ",
    "print(", "import ", "from ", "class ", ">>>",
    "==", "<=", ">=", "!=", "->", "//", "/*", "*/",
    "{", "}", ";", "https://", "http://", "www."
)

def is_code_or_url_syntax(line: str) -> bool:
    """Phát hiện dòng mã nguồn, URL, hoặc biểu thức toán học để bypass các luật văn xuôi."""
    s = line.strip()
    if any(kw in s for kw in _CODE_SYNTAX_KEYWORDS):
        return True
    if "=" in s and not any(w in s for w in ("và", "của", "là", "trong", "được", "có", "với")):
        return True
    return False


# R2: Đầu mục số thứ tự: 1, A -> 1. A
_R2_PATTERN = re.compile(
    r"^(\s*\d{1,2}),\s+([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ])",
    re.MULTILINE
)

# R3: Dấu ngoặc kép
_R3_OPEN_PATTERN = re.compile(r"(^|\s)\?([A-Za-zÀ-ỹ]{2,})")
_R3_CLOSE_PATTERN = re.compile(r"([A-Za-zÀ-ỹ]{2,})\?([,.;:])")

# R4: Thiếu khoảng trắng sau dấu chấm: học.Trong -> học. Trong
_DOMAIN_EXTENSIONS = frozenset({"com", "vn", "edu", "org", "net", "gov", "io", "html", "php"})
_R4_PATTERN = re.compile(r"([a-zà-ỹ0-9]+)\.([A-ZÀ-Ỹ][a-zà-ỹ]+)")

# R5: Dấu phẩy thành dấu chấm trước 15 liên từ mở đầu mệnh đề
_DISCOURSE_CONNECTORS = (
    "Tuy nhiên", "Do đó", "Vì vậy", "Đồng thời", "Mặt khác",
    "Bên cạnh đó", "Ngược lại", "Tóm lại", "Ngoài ra", "Trước hết",
    "Thứ nhất", "Thứ hai", "Như vậy", "Đặc biệt", "Hơn nữa"
)
_R5_PATTERN = re.compile(
    r"([a-zà-ỹA-ZÀ-Ỹ0-9]),\s+(" + "|".join(re.escape(w) for w in _DISCOURSE_CONNECTORS) + r")\b"
)

# R6: Khử khoảng trắng trước dấu câu
_R6_COMMA_PATTERN = re.compile(r"([a-zà-ỹA-ZÀ-Ỹ]{2,})\s+,")
_R6_DOT_PATTERN = re.compile(r"([a-zà-ỹA-ZÀ-Ỹ0-9]{2,})\s+\.(?=\s|$|\"|\x27)")
_R6_OTHER_PATTERN = re.compile(r"([a-zà-ỹA-ZÀ-Ỹ0-9]{2,})\s+([;:!])")


def rule_r1_dash(text: str) -> str:
    """Khôi phục dấu gạch ngang độc lập bị VietOCR nhận nhầm thành '?': ' ? ' -> ' - '."""
    if "|" in text:
        return text
    def _replace_dash(m):
        left = m.group(1)
        right = m.group(2)
        if left.endswith("?") or right.startswith("?"):
            return m.group(0)
        return f"{left} - {right}"
    return re.sub(r"(\S+)\s+\?\s+(\S+)", _replace_dash, text)


def rule_r2_numbered_bullet(text: str) -> str:
    """Chuẩn hóa đầu mục số thứ tự bị nhầm dấu phẩy: '1, A' -> '1. A'."""
    return _R2_PATTERN.sub(r"\1. \2", text)


def rule_r3_quotes(text: str) -> str:
    """Khôi phục dấu ngoặc kép mở và đóng an toàn."""
    t = _R3_OPEN_PATTERN.sub(r'\1"\2', text)
    t = _R3_CLOSE_PATTERN.sub(r'\1"\2', t)
    return t


def rule_r4_missing_space_after_punct(text: str) -> str:
    """Tách khoảng trắng sau dấu chấm: 'học.Trong' -> 'học. Trong' (loại trừ tên miền/số)."""
    def _replace(m):
        left = m.group(1)
        right = m.group(2)
        if right.lower() in _DOMAIN_EXTENSIONS:
            return m.group(0)
        return f"{left}. {right}"
    return _R4_PATTERN.sub(_replace, text)


def rule_r5_comma_to_dot_new_sentence(text: str) -> str:
    """Sửa dấu phẩy thành dấu chấm trước 15 liên từ mở đầu mệnh đề."""
    return _R5_PATTERN.sub(r"\1. \2", text)


def rule_r6_space_before_punct(text: str) -> str:
    """Khử khoảng trắng trước dấu câu: 'từ ,' -> 'từ,', 'từ .' -> 'từ.'."""
    t = _R6_COMMA_PATTERN.sub(r"\1,", text)
    t = _R6_DOT_PATTERN.sub(r"\1.", t)
    t = _R6_OTHER_PATTERN.sub(r"\1\2", t)
    return t


def clean_universal_punctuation(text: str, mode: str = "c3") -> str:
    """
    Chuẩn hóa dấu câu & hình thức văn bản tiếng Việt phổ quát (Giai đoạn 2C).
    Các chế độ:
    - 'c1': R1 (Gạch ngang) + R2 (Đầu mục số thứ tự)
    - 'c2': C1 + R3 (Ngoặc kép) + R4 (Cách sau chấm) + R5 (Chấm câu mới)
    - 'c3': C2 + R6 Safe (Khử khoảng trắng trước dấu câu) + Code Guard
    """
    if not isinstance(text, str) or not text.strip():
        return text

    m = mode.lower()
    if m not in ("c1", "c2", "c3"):
        return text

    lines = text.split("\n")
    processed_lines = []

    for line in lines:
        if not line.strip():
            processed_lines.append(line)
            continue

        # Code guard: các dòng mã nguồn, cú pháp lệnh hoặc URL được bảo vệ tuyệt đối
        if m in ("c2", "c3") and is_code_or_url_syntax(line):
            processed_lines.append(line)
            continue

        cur = line
        # Tầng C1
        if m in ("c1", "c2", "c3"):
            cur = rule_r1_dash(cur)
            cur = rule_r2_numbered_bullet(cur)

        # Tầng C2
        if m in ("c2", "c3"):
            cur = rule_r3_quotes(cur)
            cur = rule_r4_missing_space_after_punct(cur)
            cur = rule_r5_comma_to_dot_new_sentence(cur)

        # Tầng C3
        if m == "c3":
            cur = rule_r6_space_before_punct(cur)

        processed_lines.append(cur)

    return "\n".join(processed_lines)


def clean_repeated_prediction(
    text: str,
    max_repeat: int = 3,
    ngram_sizes: Tuple[int, ...] = (1, 2, 3),
    enable_binary_filter: bool = False,
    enable_question_to_dash: bool = False,
    enable_universal_punctuation: bool = True,
    punctuation_mode: str = "c3",
) -> str:
    """
    HẬU XỬ LÝ TỔNG QUÁT (DOMAIN-AGNOSTIC):
    1. Triệt tiêu chuỗi nhị phân rác khi enable_binary_filter=True (mặc định=False để tôn trọng dữ liệu thật).
    2. Cắt tỉa mọi chuỗi lặp n-gram (n=1, 2, 3) lặp liên tiếp >= max_repeat lần (mặc định=3 bảo vệ từ láy 2 từ).
    3. Cắt tỉa các dãy ký tự đơn lẻ lặp bất thường kéo dài (>= 5 ký tự không phải số và khoảng trắng).
    4. Chuẩn hóa dấu câu: Tuỳ chọn khôi phục dấu '?' thành '–' khi enable_question_to_dash=True.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Triệt tiêu chuỗi nhị phân rác (chỉ kích hoạt khi enable_binary_filter=True)
    if enable_binary_filter:
        compact = text.replace(" ", "").strip()
        if len(compact) >= 8:
            binary_like_count = sum(1 for c in compact if c in {'0', '1', '.', '-', 'l', 'I', '|'})
            if binary_like_count / len(compact) > 0.85:
                return ""

    # 2. Cắt tỉa hiện tượng lặp từ vô tận theo cơ chế N-gram tổng quát (yêu cầu max_repeat >= 2)
    if max_repeat >= 2:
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
    else:
        cleaned_text = text

    # 3. Chuẩn hóa dấu gạch ngang dài (Em-dash) tổng quát:
    # Do VietOCR map em-dash ngoài từ điển thành ?, khôi phục lại ? cô lập thành – khi bật tùy chọn
    if enable_question_to_dash:
        cleaned_text = re.sub(r'(\s)\?(\s)', r'\1–\2', cleaned_text)
        cleaned_text = re.sub(r'(\w)\s*\?\s*(\w)', r'\1 – \2', cleaned_text)

    # 4. Chuẩn hóa dấu câu phổ quát tiếng Việt (GĐ 2C)
    if enable_universal_punctuation:
        active_mode = punctuation_mode.lower()
        if active_mode != "none":
            cleaned_text = clean_universal_punctuation(cleaned_text, mode=active_mode)

    return cleaned_text.strip()


def clean_autoregressive_degeneration(
    text: str,
    box: Optional[Any] = None,
    aspect_ratio: Optional[float] = None,
    mean_prob: float = 1.0,
    alpha: float = 3.6,
    min_prob: float = 0.40,
    noise_prob_thresh: float = 0.35,
) -> str:
    """
    Chặn Ảo giác Lặp Suy Biến Giải Mã Độc Lập Miền Dữ Liệu (Mục 1.5):
    1. Phát hiện và loại bỏ các hộp nhiễu đè lên icon/thanh công cụ đồ họa có độ tự tin cực thấp kết hợp dị thường hình học.
    2. Cắt tỉa an toàn chuỗi giải mã tại điểm bắt đầu chu kỳ lặp suy biến (Runaway Degenerative Tail)
       dựa trên giới hạn vật lý mật độ ký tự (N_chars > alpha * AR hoặc nchars >= 115) kết hợp lặp chu kỳ token n-gram
       hoặc sụp đổ từ vựng đuôi (Collapsed Vocabulary Tail).
    3. Bảo vệ 100% các câu ghép, danh sách liệt kê từ nối (và, the, and, a, to) và công thức toán học có độ tự tin cao.
    4. Hoàn toàn độc lập miền dữ liệu, độc lập ngôn ngữ, 0 sử dụng bất kỳ từ điển từ khóa cứng nào.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    has_measured_ar = (aspect_ratio is not None) or (box is not None)
    ar = aspect_ratio
    if ar is None and box is not None:
        try:
            pts = np.array(box, dtype=np.float32).reshape(-1, 2)
            w = max(float(np.max(pts[:, 0]) - np.min(pts[:, 0])), 1.0)
            h = max(float(np.max(pts[:, 1]) - np.min(pts[:, 1])), 1.0)
            ar = w / h
        except Exception:
            ar = None
            has_measured_ar = False

    nchars = len(text)
    density = (nchars / max(ar, 0.1)) if (has_measured_ar and ar is not None and ar > 0) else 0.0

    # 1. Loại bỏ hộp nhiễu đồ họa (Noise Graphic Icon Guard)
    if has_measured_ar and ar is not None:
        if mean_prob < noise_prob_thresh:
            if ar < 0.30 or density > 6.0:
                return ""
        if ar < 0.40 and nchars >= 6 and mean_prob < 0.45:
            counts = {c: text.count(c) for c in set(text)}
            if max(counts.values()) / nchars >= 0.60:
                return ""

    tokens = text.split()
    if len(tokens) <= 3:
        return text.strip()

    # 2. Phát hiện và dập tắt chu kỳ suy biến giải mã lặp ở phần đuôi (Runaway Degenerative Tail)
    # Ràng buộc hình học vật lý & xác suất: Chỉ nghi ngờ khi vi phạm giới hạn mật độ hoặc chạm trần độ dài Seq2Seq
    if has_measured_ar:
        is_suspect = (density > alpha) or (nchars >= 115)
    else:
        is_suspect = (nchars >= 115) or (mean_prob < min_prob)

    if not is_suspect or len(tokens) < 6:
        return text.strip()

    # Bảo vệ câu có độ tự tin cao: nếu không có chu kỳ lặp n-gram liên tiếp >= 3 lần thì bảo toàn trọn vẹn
    if mean_prob >= 0.70 and nchars < 115 and (density <= alpha * 1.2 if has_measured_ar else True):
        has_strict_consecutive_loop = False
        for n in (1, 2, 3):
            for i in range(len(tokens) - 3 * n + 1):
                pat = tokens[i : i + n]
                if tokens[i + n : i + 2 * n] == pat and tokens[i + 2 * n : i + 3 * n] == pat:
                    has_strict_consecutive_loop = True
                    break
            if has_strict_consecutive_loop:
                break
        if not has_strict_consecutive_loop:
            return text.strip()

    runaway_starts = []

    # A. Chu kỳ n-gram lặp liên tiếp (n in 1, 2, 3, 4)
    for n in (1, 2, 3, 4):
        for i in range(len(tokens) - 2 * n + 1):
            pattern = tokens[i : i + n]
            rep_count = 1
            j = i + n
            while j + n <= len(tokens) and tokens[j : j + n] == pattern:
                rep_count += 1
                j += n
            if rep_count >= 3 or (rep_count >= 2 and n >= 2 and i >= len(tokens) // 3):
                if i >= 4:
                    runaway_starts.append(i)

    # B. Sụp đổ từ vựng ở phần đuôi (Collapsed Vocabulary Tail)
    # Chỉ xem là suy biến khi có ÍT NHẤT 2 từ lặp lại VÀ tỷ lệ từ vựng duy nhất sụp đổ (unique/total <= 0.50).
    # Cơ chế này bảo vệ 100% các câu tự nhiên có từ nối (và, the, a, to, của) lặp lại giữa các danh từ khác nhau!
    for i in range(len(tokens)):
        tok = tokens[i]
        occurrences = [i]
        for j in range(i + 1, min(len(tokens), i + 20)):
            if tokens[j] == tok and j - occurrences[-1] <= 4:
                occurrences.append(j)
        if len(occurrences) >= 3 or (len(occurrences) >= 2 and len(tokens) >= 15 and i >= len(tokens) // 3):
            span = tokens[occurrences[0]:]
            if len(span) >= 6:
                c = {t: span.count(t) for t in set(span)}
                repeating_tokens = sum(1 for v in c.values() if v >= 2)
                unique_ratio = len(c) / len(span)
                if repeating_tokens >= 2 and unique_ratio <= 0.50:
                    runaway_starts.append(occurrences[0])

    if runaway_starts:
        first_cut = min(runaway_starts)
        if first_cut > 0 and tokens.count(tokens[first_cut - 1]) >= 2:
            first_cut -= 1
        if first_cut >= 4:
            prefix = " ".join(tokens[:first_cut]).strip()
            prefix = re.sub(r"[,;:\s–—-]+$", "", prefix).strip()
            if prefix:
                return prefix

    return text.strip()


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
