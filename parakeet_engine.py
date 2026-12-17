"""
Local NVIDIA Parakeet-TDT-0.6B-v2 (int8) engine via sherpa-onnx.
~0.49s avg latency on MacBook Air (6x faster than Whisper Large-v3-Turbo) with lower WER on whispers.
"""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
FT_V3_FP32_DIR = MODELS_DIR / "parakeet-personal-fp32"
TMP_FT_V3_FP32_DIR = Path("/tmp/parakeet_ft_v3_fp32")
FT_V2_FP32_DIR = MODELS_DIR / "parakeet-tdt-0.6b-v2-whisper-ft-v2-fp32"
TMP_FT_V2_FP32_DIR = Path("/tmp/parakeet_ft_v2_fp32")
FT_FP32_DIR = MODELS_DIR / "parakeet-tdt-0.6b-v2-whisper-ft-fp32"
TMP_FT_FP32_DIR = Path("/tmp/parakeet_ft_fp32")
FT_MODEL_DIR = MODELS_DIR / "parakeet-tdt-0.6b-v2-whisper-ft"
TMP_FT_DIR = Path("/tmp/parakeet_ft_out")
MODEL_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
MODEL_DIR = MODELS_DIR / MODEL_NAME
TMP_BENCH_DIR = Path("/tmp/asr_bench") / MODEL_NAME
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{MODEL_NAME}.tar.bz2"
)


def ensure_parakeet_model() -> tuple[Path, bool]:
    """Returns (model_dir, is_fp32)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Prefer V3 personal fine-tuned fp32 whisper model (auto-labeled 198 clips)
    if (FT_V3_FP32_DIR / "encoder.onnx").exists():
        return FT_V3_FP32_DIR, True
    if (TMP_FT_V3_FP32_DIR / "encoder.onnx").exists():
        print(f"Installing fine-tuned V3 fp32 Parakeet model into {FT_V3_FP32_DIR}...", flush=True)
        shutil.move(str(TMP_FT_V3_FP32_DIR), str(FT_V3_FP32_DIR))
        return FT_V3_FP32_DIR, True

    # 2. Fallback to V2 personal fine-tuned fp32 whisper model (19.8% Val WER)
    if (FT_V2_FP32_DIR / "encoder.onnx").exists():
        return FT_V2_FP32_DIR, True
    if (TMP_FT_V2_FP32_DIR / "encoder.onnx").exists():
        print(f"Installing fine-tuned V2 fp32 Parakeet model into {FT_V2_FP32_DIR}...", flush=True)
        shutil.move(str(TMP_FT_V2_FP32_DIR), str(FT_V2_FP32_DIR))
        return FT_V2_FP32_DIR, True

    # 2. Fallback to V1 personal fine-tuned fp32 whisper model (22.7% Val WER)
    if (FT_FP32_DIR / "encoder.onnx").exists():
        return FT_FP32_DIR, True
    if (TMP_FT_FP32_DIR / "encoder.onnx").exists():
        print(f"Installing fine-tuned fp32 Parakeet model into {FT_FP32_DIR}...", flush=True)
        shutil.move(str(TMP_FT_FP32_DIR), str(FT_FP32_DIR))
        return FT_FP32_DIR, True

    # 2. Fallback to personal fine-tuned int8 model
    if (FT_MODEL_DIR / "encoder.int8.onnx").exists():
        return FT_MODEL_DIR, False
    if (TMP_FT_DIR / "encoder.int8.onnx").exists():
        print(f"Installing fine-tuned int8 Parakeet model into {FT_MODEL_DIR}...", flush=True)
        shutil.move(str(TMP_FT_DIR), str(FT_MODEL_DIR))
        return FT_MODEL_DIR, False

    # 3. Fallback to base pretrained Parakeet int8
    if (MODEL_DIR / "encoder.int8.onnx").exists():
        return MODEL_DIR, False

    # Reuse already-downloaded benchmark copy if present (zero re-download!)
    if (TMP_BENCH_DIR / "encoder.int8.onnx").exists():
        print(f"Moving cached {MODEL_NAME} into {MODELS_DIR}...", flush=True)
        shutil.move(str(TMP_BENCH_DIR), str(MODEL_DIR))
        return MODEL_DIR, False

    tgz = MODELS_DIR / f"{MODEL_NAME}.tar.bz2"
    print(f"Downloading {MODEL_NAME} (~450 MB)...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, tgz)
    with tarfile.open(tgz, "r:bz2") as tf:
        tf.extractall(MODELS_DIR)
    tgz.unlink(missing_ok=True)
    return MODEL_DIR, False


def _ensure_bpe_vocab(model_dir: Path) -> Path:
    """Build SentencePiece-style bpe.vocab from tokens.txt for per-stream hotword boosting."""
    target = model_dir / "bpe.vocab"
    if target.exists() and target.stat().st_size > 100:
        return target
    tokens_path = model_dir / "tokens.txt"
    lines: list[str] = []
    for idx, raw in enumerate(tokens_path.read_text(encoding="utf-8").splitlines()):
        if not raw.strip():
            continue
        tok = raw.rsplit(" ", 1)[0]
        lines.append(f"{tok}\t{-idx * 0.01:.4f}")
    content = "\n".join(lines) + "\n"
    try:
        target.write_text(content, encoding="utf-8")
        return target
    except Exception:
        fallback = Path("/tmp/parakeet_bpe.vocab")
        fallback.write_text(content, encoding="utf-8")
        return fallback


class ParakeetEngine:
    def __init__(self, num_threads: int = 4, use_hotwords: bool = True) -> None:
        import sherpa_onnx

        model_dir, is_fp32 = ensure_parakeet_model()
        suffix = ".onnx" if is_fp32 else ".int8.onnx"
        self.hotwords_enabled = use_hotwords
        if use_hotwords:
            bpe_vocab = _ensure_bpe_vocab(model_dir)
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_dir / f"encoder{suffix}"),
                decoder=str(model_dir / f"decoder{suffix}"),
                joiner=str(model_dir / f"joiner{suffix}"),
                tokens=str(model_dir / "tokens.txt"),
                num_threads=num_threads,
                decoding_method="modified_beam_search",
                max_active_paths=4,
                bpe_vocab=str(bpe_vocab),
                modeling_unit="bpe",
                hotwords_score=2.0,
                model_type="nemo_transducer",
            )
        else:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_dir / f"encoder{suffix}"),
                decoder=str(model_dir / f"decoder{suffix}"),
                joiner=str(model_dir / f"joiner{suffix}"),
                tokens=str(model_dir / "tokens.txt"),
                num_threads=num_threads,
                model_type="nemo_transducer",
            )

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        hotwords: list[str] | None = None,
    ) -> str:
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32, copy=False)
        hw_str = None
        if self.hotwords_enabled and hotwords:
            cleaned = [w.strip() for w in hotwords if w and w.strip() and len(w.strip()) >= 2]
            if cleaned:
                hw_str = "\n".join(cleaned[:60])
        stream = self.recognizer.create_stream(hotwords=hw_str) if hw_str else self.recognizer.create_stream()
        stream.accept_waveform(sr, audio)
        self.recognizer.decode_stream(stream)
        return (stream.result.text or "").strip()
