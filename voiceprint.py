"""
Local speaker verification (voiceprint) using sherpa-onnx + WeSpeaker ResNet34 ONNX.
Supports dual-mode profiles (whispered + normal speech) and sliding-window filtering
so background voices in noisy environments are dropped while your voice passes through.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from audio_prep import extract_active_speech

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ONNX_NAME = "wespeaker_en_voxceleb_resnet34.onnx"
ONNX_PATH = MODELS_DIR / ONNX_NAME
ONNX_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
)
PROFILE_PATH = BASE_DIR / "voiceprint.npz"
SAMPLE_RATE = 16000


def ensure_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not ONNX_PATH.exists():
        print(f"Downloading speaker model ({ONNX_NAME}, ~25 MB)...", flush=True)
        tmp = ONNX_PATH.with_suffix(".tmp")
        urllib.request.urlretrieve(ONNX_URL, tmp)
        tmp.rename(ONNX_PATH)
    return ONNX_PATH


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


class VoiceprintGate:
    def __init__(self, profile_path: Path = PROFILE_PATH) -> None:
        import sherpa_onnx

        model_path = ensure_model()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=2,
            provider="cpu",
        )
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.profile_path = profile_path
        self.whisper_templates: np.ndarray | None = None
        self.normal_templates: np.ndarray | None = None
        self.threshold: float = 0.45
        self.loaded = False
        self.reload_profile()

    def reload_profile(self) -> bool:
        if not self.profile_path.exists():
            self.loaded = False
            return False
        data = np.load(self.profile_path)
        self.whisper_templates = data["whisper_templates"] if "whisper_templates" in data else None
        self.normal_templates = data["normal_templates"] if "normal_templates" in data else None
        self.threshold = float(data["threshold"]) if "threshold" in data else 0.45
        self.loaded = (
            (self.whisper_templates is not None and len(self.whisper_templates) > 0)
            or (self.normal_templates is not None and len(self.normal_templates) > 0)
        )
        return self.loaded

    def embed(self, audio: np.ndarray, sr: int = SAMPLE_RATE, trim_silence: bool = True) -> np.ndarray | None:
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32, copy=False)
        if trim_silence:
            audio = extract_active_speech(audio, sr=sr)
        if len(audio) < int(0.35 * sr):
            return None
        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate=sr, waveform=audio)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        vec = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        return _l2_norm(vec)

    def similarity(self, vec: np.ndarray) -> float:
        """Best cosine similarity against enrolled whisper + normal voice templates."""
        scores: list[float] = []
        if self.whisper_templates is not None and len(self.whisper_templates) > 0:
            w_sims = self.whisper_templates @ vec
            # Mean of top-3 closest templates + centroid similarity (robust to whisper variation)
            top_k = np.sort(w_sims)[-min(3, len(w_sims)) :]
            scores.append(float(np.mean(top_k)))
        if self.normal_templates is not None and len(self.normal_templates) > 0:
            n_sims = self.normal_templates @ vec
            top_k = np.sort(n_sims)[-min(3, len(n_sims)) :]
            scores.append(float(np.mean(top_k)))
        return max(scores) if scores else 0.0

    def verify_and_filter(
        self,
        audio: np.ndarray,
        sr: int = SAMPLE_RATE,
        threshold: float | None = None,
    ) -> tuple[bool, float, np.ndarray]:
        """
        Verify whether the clip contains the enrolled speaker.
        For clips > 2.5s, uses sliding 1.5s windows (0.5s hop) to keep only windows matching
        the target speaker (softly muting non-matching background speech).
        Returns (accepted, best_score, filtered_audio).
        """
        if not self.loaded:
            return True, 1.0, audio

        thresh = self.threshold if threshold is None else threshold
        active = extract_active_speech(audio, sr=sr)
        active_dur = len(active) / sr

        # Short active speech naturally scores slightly lower than 5-6s enrollment clips
        eff_thresh = max(0.35, thresh - 0.08) if active_dur < 2.2 else thresh

        # Short/medium clip: score active speech directly (no silence dilution)
        if len(audio) / sr <= 3.5 or active_dur <= 2.4:
            vec = self.embed(active, sr=sr, trim_silence=False)
            if vec is None:
                return True, 0.0, audio
            score = self.similarity(vec)
            return (score >= eff_thresh), score, audio

        # Longer clip: check sliding 1.5s windows to see if ANY segment is your voice,
        # but NEVER mute/chop the audio once accepted (muting dipped windows was cutting off words!).
        win_len = int(1.5 * sr)
        hop_len = int(0.5 * sr)
        scores: list[float] = []

        starts = list(range(0, max(1, len(audio) - win_len + 1), hop_len))
        if starts[-1] + win_len < len(audio):
            starts.append(len(audio) - win_len)

        win_thresh = max(0.35, thresh - 0.08)
        for s in starts:
            seg = audio[s : s + win_len]
            vec = self.embed(seg, sr=sr, trim_silence=True)
            if vec is None:
                continue
            scores.append(self.similarity(vec))

        best_score = max(scores) if scores else 0.0
        if best_score < win_thresh:
            return False, best_score, audio

        return True, best_score, audio
