"""
Local neural speech denoiser using sherpa-onnx + GTCRN (~520 KB ONNX, ~15-25ms on CPU).
Removes steady/room background noise before voiceprint scoring and Whisper transcription,
with a whisper-safety guard so ultra-soft whispers are never wiped out.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
GTCRN_NAME = "gtcrn_simple.onnx"
GTCRN_PATH = MODELS_DIR / GTCRN_NAME
GTCRN_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speech-enhancement-models/gtcrn_simple.onnx"
)
SAMPLE_RATE = 16000


def ensure_gtcrn_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not GTCRN_PATH.exists():
        print(f"Downloading GTCRN neural denoiser ({GTCRN_NAME})...", flush=True)
        tmp = GTCRN_PATH.with_suffix(".tmp")
        urllib.request.urlretrieve(GTCRN_URL, tmp)
        tmp.rename(GTCRN_PATH)
    return GTCRN_PATH


class NeuralDenoiser:
    def __init__(self) -> None:
        import sherpa_onnx

        model_path = ensure_gtcrn_model()
        cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(model_path)),
                num_threads=2,
                provider="cpu",
            )
        )
        self.denoiser = sherpa_onnx.OfflineSpeechDenoiser(cfg)

    def denoise(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        """
        Run GTCRN neural speech enhancement on boosted 16 kHz float32 audio.
        Includes a whisper-safety guard: if the denoiser suppresses >85% of RMS energy
        (rare edge case on very breathy whispers), gently blends back 35% of original
        so soft consonants are never lost.
        """
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32, copy=False)
        if len(audio) < int(0.1 * sr):
            return audio

        in_rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-8
        result = self.denoiser(audio, sr)
        out = np.asarray(result.samples, dtype=np.float32)

        # Match length if model padded/trimmed a few samples
        if len(out) > len(audio):
            out = out[: len(audio)]
        elif len(out) < len(audio):
            out = np.pad(out, (0, len(audio) - len(out)))

        out_rms = float(np.sqrt(np.mean(out ** 2)))
        if out_rms < 0.15 * in_rms:
            # Whisper-safety blend so ultra-soft unvoiced speech isn't erased
            out = 0.65 * out + 0.35 * audio

        # Re-normalize peak safely
        peak = float(np.max(np.abs(out)))
        if peak > 0.92:
            out = out * (0.92 / peak)

        return out.astype(np.float32)
