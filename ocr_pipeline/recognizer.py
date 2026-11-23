"""
Module: ocr_pipeline/recognizer.py
Mô tả: Bộ nhận dạng chữ tiếng Việt VietOCR (VGG-Seq2Seq) tối ưu hóa toán học:
- TorchScript Frozen CNN (torch.jit.freeze) gộp Conv2D + BatchNorm2D + ReLU.
- Precomputed Attention Projection (P_e = W_e * enc_outputs + b) tính toán 1 lần duy nhất ngoài vòng lặp.
- Native PyTorch Tensor Loop giải mã chuỗi trực tiếp trên tensor CPU.
- Ghim 4 luồng PyTorch (torch.set_num_threads(4)) chống quá nhiệt và tranh chấp cache.
- Khóa cứng max_seq_length=128, PIL.Image.LANCZOS, và warpPerspective INTER_CUBIC + pad=3px.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image

from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor
from vietocr.tool.translate import process_input
from vietocr.tool import translate

from .config import OcrConfig
from .geometry import crop_and_fix_orientation

# Bảo tồn tham chiếu hàm dịch gốc nguyên bản của VietOCR ở cấp module
_VIETOCR_ORIG_TRANSLATE = translate.translate


def fast_translate(
    img: torch.Tensor,
    model: nn.Module,
    max_seq_length: int = 128,
    sos_token: int = 1,
    eos_token: int = 2,
    return_probs: bool = False
) -> Union[List[List[int]], Tuple[List[List[int]], List[float]]]:
    """
    Giải mã Seq2Seq tối ưu hóa: Precomputed Attention Projection + Native PyTorch Tensor Loop.
    Bảo toàn 100% tính chính xác toán học so với mã nguồn gốc (sai số < 1e-6).
    Hỗ trợ tính toán độ tự tin trung bình (mean_prob) của chuỗi giải mã cho mỗi dòng khi return_probs=True.
    """
    model.eval()
    device = img.device
    batch_size = img.shape[0]

    with torch.no_grad():
        src = model.cnn(img)
        memory = model.transformer.forward_encoder(src)
        hidden, encoder_outputs = memory

        # 1. Trích xuất trọng số linear_in của Attention
        attn = model.transformer.decoder.attention
        W = attn.attn.weight
        b = attn.attn.bias
        dec_hid_dim = hidden.shape[1]
        W_h = W[:, :dec_hid_dim]
        W_e = W[:, dec_hid_dim:]

        # 2. Tiền tính toán Attention Projection P_e (Thực hiện DUY NHẤT 1 LẦN ngoài vòng lặp)
        enc_perm = encoder_outputs.permute(1, 0, 2)
        P_e = torch.matmul(enc_perm, W_e.t()) + b

        # 3. Native PyTorch Tensor Loop
        translated_tensor = torch.full((batch_size, max_seq_length + 2), sos_token, dtype=torch.long, device=device)
        probs_tensor = torch.zeros((batch_size, max_seq_length + 2), dtype=torch.float32, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        curr_token = torch.full((batch_size,), sos_token, dtype=torch.long, device=device)

        seq_len = 0
        while seq_len <= max_seq_length and not finished.all():
            input_emb = model.transformer.decoder.dropout(model.transformer.decoder.embedding(curr_token.unsqueeze(0)))

            # Chiếu hidden state qua W_h, cộng với P_e đã tính sẵn
            P_h = torch.matmul(hidden, W_h.t()).unsqueeze(1)
            energy = torch.tanh(P_h + P_e)
            a = attn.v(energy).squeeze(2)
            a = F.softmax(a, dim=1).unsqueeze(1)

            weighted = torch.bmm(a, enc_perm).permute(1, 0, 2)
            rnn_input = torch.cat((input_emb, weighted), dim=2)

            output, hidden = model.transformer.decoder.rnn(rnn_input, hidden.unsqueeze(0))
            hidden = hidden.squeeze(0)

            prediction = model.transformer.decoder.fc_out(
                torch.cat((output.squeeze(0), weighted.squeeze(0), input_emb.squeeze(0)), dim=1)
            )
            step_softmax = F.softmax(prediction, dim=-1)
            next_token = torch.argmax(step_softmax, dim=-1)
            step_prob = step_softmax.gather(1, next_token.unsqueeze(1)).squeeze(1)

            seq_len += 1
            translated_tensor[:, seq_len] = next_token
            probs_tensor[:, seq_len] = step_prob
            finished = finished | (next_token == eos_token)
            curr_token = next_token

        trans_list = translated_tensor[:, :seq_len + 1].cpu().numpy().tolist()
        if not return_probs:
            return trans_list

        mean_probs = []
        for b_idx in range(batch_size):
            toks = trans_list[b_idx][1:]
            if eos_token in toks:
                eos_idx = toks.index(eos_token)
                valid_probs = probs_tensor[b_idx, 1:1 + eos_idx + 1].cpu().numpy()
            else:
                valid_probs = probs_tensor[b_idx, 1:seq_len + 1].cpu().numpy()
            m_prob = float(np.mean(valid_probs)) if len(valid_probs) > 0 else 1.0
            mean_probs.append(m_prob)

        return trans_list, mean_probs


def _load_vietocr_config(model_name: str) -> Cfg:
    """
    Tải cấu hình VietOCR an toàn với chiến lược bộ đệm ngoại tuyến (offline caching):
    1. Kiểm tra cấu hình cục bộ tại models/configs/{model_name}.yml hoặc models/{model_name}.yml.
    2. Nếu không có file cục bộ, thử tải từ vocr.vn qua Cfg.load_config_from_name(model_name)
       và tự động lưu vào models/configs/{model_name}.yml để dùng offline.
    3. Nếu kết nối mạng / DNS vocr.vn lỗi, fallback tự động về cấu hình cục bộ nếu có.
    """
    search_dirs = [
        Path("models/configs"),
        Path("models"),
        Path(__file__).resolve().parent.parent / "models" / "configs",
        Path(__file__).resolve().parent.parent / "models",
    ]
    candidates = []
    for d in search_dirs:
        candidates.extend([
            d / f"{model_name}.yml",
            d / f"{model_name}.yaml",
            d / f"{model_name.replace('-', '_')}.yml",
            d / f"{model_name.replace('_', '-')}.yml",
        ])

    for c in candidates:
        if c.is_file():
            try:
                return Cfg.load_config_from_file(str(c.resolve()))
            except Exception:
                pass

    try:
        cfg = Cfg.load_config_from_name(model_name)
        try:
            cache_dir = Path("models/configs")
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / f"{model_name}.yml"
            with open(cache_file, "w", encoding="utf-8") as f:
                yaml.dump(dict(cfg), f)
        except Exception:
            pass
        return cfg
    except Exception as exc:
        for c in candidates:
            if c.is_file():
                return Cfg.load_config_from_file(str(c.resolve()))
        raise ConnectionError(
            f"Không thể tải cấu hình VietOCR cho '{model_name}' từ vocr.vn và không có cấu hình offline tại models/configs/{model_name}.yml: {exc}"
        ) from exc


class VietOcrRecognizer:
    """
    Stage 2: Quản lý nhận diện chữ tiếng Việt bằng VietOCR (VGG-Seq2Seq / VGG-Transformer).
    Tối ưu hóa:
    - TorchScript Frozen CNN Encoder.
    - Precomputed Attention Decoder fast_translate (cho Seq2Seq).
    - Full-Page Dynamic Width Bucketing.
    - Khóa cứng max_seq_length=128 và PIL.Image.LANCZOS.
    """
    def __init__(
        self,
        config: Optional[Union[OcrConfig, str]] = None,
        config_name: Optional[str] = None,
        num_threads: Optional[int] = None
    ):
        if isinstance(config, str):
            config_name = config
            config = None
        if config is None:
            config = OcrConfig()
        self.config = config

        cfg_threads = getattr(self.config, "torch_threads", getattr(self.config, "cpu_threads", 4))
        threads = num_threads if num_threads is not None else cfg_threads
        torch.set_num_threads(threads)

        model_name = config_name or self.config.vietocr_model_name
        self.model_name = model_name
        self.max_seq_length = 128  # Khóa cứng trần 128 ký tự theo H2.6

        vietocr_config = _load_vietocr_config(model_name)
        vietocr_config["device"] = "cpu"
        vietocr_config["predictor"]["beamsearch"] = self.config.beamsearch

        # Ưu tiên sử dụng trọng số mô hình cục bộ nếu có sẵn trong thư mục models/
        local_weights = Path("models") / f"{model_name}.pth"
        if not local_weights.exists():
            local_weights = Path(__file__).resolve().parent.parent / "models" / f"{model_name}.pth"
        if local_weights.exists():
            vietocr_config["weights"] = str(local_weights.resolve())

        self.is_transformer = (vietocr_config.get("seq_modeling") == "transformer") or ("transformer" in model_name)
        self.predictor = Predictor(vietocr_config)
        self.predictor.model.eval()

        # Đóng băng CNN Encoder bằng TorchScript
        with torch.no_grad():
            dummy_cnn = torch.randn(1, 3, 32, 512)
            traced_cnn = torch.jit.trace(self.predictor.model.cnn, dummy_cnn)
            self.predictor.model.cnn = torch.jit.freeze(traced_cnn)

        # Lưu bản translate gốc nguyên bản (từ module gốc) và patch nếu là mô hình Seq2Seq
        self._orig_translate = _VIETOCR_ORIG_TRANSLATE
        if not self.is_transformer:
            self._patch_vietocr_translate()

    def _patch_vietocr_translate(self):
        max_len = self.max_seq_length
        def _patched_translate(img, model, max_seq_length=max_len, sos_token=1, eos_token=2):
            if (
                not hasattr(model, "transformer")
                or not hasattr(model.transformer, "decoder")
                or not hasattr(model.transformer.decoder, "rnn")
            ):
                return _VIETOCR_ORIG_TRANSLATE(img, model, max_seq_length=max_seq_length, sos_token=sos_token, eos_token=eos_token)
            res = fast_translate(img, model, max_seq_length=max_len, sos_token=sos_token, eos_token=eos_token, return_probs=True)
            if isinstance(res, tuple):
                s_list, mean_probs = res
                probs = np.array(mean_probs, dtype=np.float32)
            else:
                s_list = res
                probs = np.ones((len(s_list),), dtype=np.float32)
            s_arr = np.array(s_list, dtype=np.int64)
            return s_arr, probs
        translate.translate = _patched_translate

    def recognize_batch(
        self,
        cropped_lines: List[Image.Image],
        return_probs: bool = False
    ) -> Union[List[str], Tuple[List[str], List[float]]]:
        """
        Nhận diện danh sách ảnh PIL dòng chữ đã cắt phối cảnh.
        Áp dụng Width Bucketing (process_input LANCZOS) và giải mã tối ưu.
        Hỗ trợ trả về độ tự tin trung bình (mean_prob) của mỗi dòng khi return_probs=True.
        """
        if not cropped_lines:
            return ([], []) if return_probs else []

        # 1. Gom nhóm theo chiều rộng (Width Bucketing)
        bucket = {}
        bucket_idx = {}
        for i, img in enumerate(cropped_lines):
            # process_input sử dụng PIL.Image.LANCZOS chuẩn xác
            img_tensor = process_input(img, 32, 32, 512)
            w_bucket = img_tensor.shape[-1]
            bucket.setdefault(w_bucket, []).append(img_tensor)
            bucket_idx.setdefault(w_bucket, []).append(i)

        # 2. Giải mã tối ưu từng bucket
        final_preds = [""] * len(cropped_lines)
        final_probs = [1.0] * len(cropped_lines)
        for w_bucket, tensor_list in bucket.items():
            batch_tensor = torch.cat(tensor_list, dim=0).to("cpu")
            if self.is_transformer:
                trans_sentence, batch_p_arr = self._orig_translate(
                    batch_tensor, self.predictor.model, max_seq_length=self.max_seq_length
                )
                if isinstance(trans_sentence, np.ndarray):
                    trans_sentence = trans_sentence.tolist()
                decoded = self.predictor.vocab.batch_decode(trans_sentence)
                batch_p = [float(p) if not np.isnan(p) else 1.0 for p in batch_p_arr] if batch_p_arr is not None else [1.0] * len(decoded)
            else:
                if return_probs:
                    trans_sentence, batch_p = fast_translate(
                        batch_tensor, self.predictor.model, max_seq_length=self.max_seq_length, return_probs=True
                    )
                else:
                    trans_sentence = fast_translate(
                        batch_tensor, self.predictor.model, max_seq_length=self.max_seq_length, return_probs=False
                    )
                    batch_p = [1.0] * len(trans_sentence)
                decoded = self.predictor.vocab.batch_decode(trans_sentence)

            for orig_idx, pred_str, prob_val in zip(bucket_idx[w_bucket], decoded, batch_p):
                final_preds[orig_idx] = pred_str
                final_probs[orig_idx] = prob_val

        if return_probs:
            return final_preds, final_probs
        return final_preds

    def recognize_lines(
        self,
        img_bgr: np.ndarray,
        polys: List[np.ndarray],
        angles: List[int]
    ) -> List[str]:
        """
        Cắt phối cảnh chính xác cao (cv2.warpPerspective + INTER_CUBIC + pad=3px)
        và nhận diện danh sách dòng chữ.
        """
        if not polys:
            return []

        cropped_lines = []
        for poly, angle in zip(polys, angles):
            line_pil = crop_and_fix_orientation(
                img_bgr, poly, angle_deg=angle, pad=self.config.box_padding
            )
            if line_pil is not None:
                cropped_lines.append(line_pil)

        if not cropped_lines:
            return []

        return self.recognize_batch(cropped_lines)


class LatinPaddleRecognizer:
    """Wrapper cho mô hình CTC latin_PP-OCRv5_mobile_rec trên ONNX Runtime."""
    def __init__(self, num_threads: int = 4):
        from paddlex import create_model
        engine_cfg = {
            "intra_op_num_threads": num_threads,
            "inter_op_num_threads": 1,
            "enable_cpu_mem_arena": True,
            "enable_mem_pattern": True
        }
        self.model = create_model(
            "latin_PP-OCRv5_mobile_rec",
            engine="onnxruntime",
            engine_config=engine_cfg
        )

    def recognize_batch(
        self,
        cropped_lines: List[Image.Image],
        return_probs: bool = False
    ) -> Union[List[str], Tuple[List[str], List[float]]]:
        if not cropped_lines:
            return ([], []) if return_probs else []

        np_lines = [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) for img in cropped_lines]
        preds = []
        probs = []
        batch_size = 16

        for i in range(0, len(np_lines), batch_size):
            chunk = np_lines[i:i + batch_size]
            results = list(self.model.predict(chunk, batch_size=len(chunk)))
            for r in results:
                preds.append(r.get("rec_text", ""))
                probs.append(float(r.get("rec_score", 1.0)))

        if return_probs:
            return preds, probs
        return preds


class HybridRecognizer:
    """
    Model 4: Hybrid Recognizer định tuyến tự động theo nhãn bố cục PP-DocLayout-S:
    - Các dòng chữ thuộc khối nhãn 'algorithm' (code) được định tuyến sang Latin/Code CTC Recognizer.
    - Các dòng chữ thông thường khác được định tuyến sang VietOCR vgg_seq2seq.
    - Hợp nhất kết quả theo đúng thứ tự đọc ban đầu.
    - Bảo toàn Invariant 1: Tuyệt đối không bỏ sót bất kỳ dòng chữ nào nếu danh sách labels bị thiếu hoặc rỗng.
    """
    def __init__(
        self,
        vietocr_rec: Optional[VietOcrRecognizer] = None,
        latin_rec: Optional[LatinPaddleRecognizer] = None,
        config: Optional[Union[OcrConfig, str]] = None,
        num_threads: Optional[int] = None
    ):
        if isinstance(config, str):
            config = None
        self.config = config or OcrConfig()
        threads = num_threads if num_threads is not None else getattr(self.config, "torch_threads", getattr(self.config, "cpu_threads", 4))
        self.vietocr = vietocr_rec or VietOcrRecognizer(self.config, config_name="vgg_seq2seq", num_threads=threads)
        self.latin = latin_rec or LatinPaddleRecognizer(num_threads=threads)

    def recognize_page_lines(
        self,
        cropped_lines: List[Image.Image],
        labels: Optional[List[str]] = None,
        return_probs: bool = False
    ) -> Union[List[str], Tuple[List[str], List[float]]]:
        if not cropped_lines:
            return ([], []) if return_probs else []

        n_lines = len(cropped_lines)
        if labels is None:
            eff_labels = ["text"] * n_lines
        elif len(labels) < n_lines:
            eff_labels = list(labels) + ["text"] * (n_lines - len(labels))
        else:
            eff_labels = list(labels[:n_lines])

        code_indices = [i for i, lbl in enumerate(eff_labels) if lbl == "algorithm"]
        text_indices = [i for i, lbl in enumerate(eff_labels) if lbl != "algorithm"]

        final_preds = [""] * n_lines
        final_probs = [1.0] * n_lines

        # 1. Nhận diện các dòng văn bản thông thường bằng VietOCR
        if text_indices:
            text_lines = [cropped_lines[i] for i in text_indices]
            t_preds, t_probs = self.vietocr.recognize_batch(text_lines, return_probs=True)
            for idx, p_str, p_val in zip(text_indices, t_preds, t_probs):
                final_preds[idx] = p_str
                final_probs[idx] = p_val

        # 2. Định tuyến các dòng mã nguồn sang Latin CTC
        if code_indices:
            code_lines = [cropped_lines[i] for i in code_indices]
            c_preds, c_probs = self.latin.recognize_batch(code_lines, return_probs=True)
            for idx, p_str, p_val in zip(code_indices, c_preds, c_probs):
                final_preds[idx] = p_str
                final_probs[idx] = p_val

        if return_probs:
            return final_preds, final_probs
        return final_preds

    def recognize_batch(
        self,
        cropped_lines: List[Image.Image],
        return_probs: bool = False
    ) -> Union[List[str], Tuple[List[str], List[float]]]:
        """Tương thích ngược giao diện recognize_batch chuẩn: mặc định chuyển tới VietOCR."""
        return self.recognize_page_lines(cropped_lines, labels=None, return_probs=return_probs)


# Alias hỗ trợ tương thích kép
TextRecognizer = VietOcrRecognizer
