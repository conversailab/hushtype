"""Audio preprocessing tuned for soft whispered speech (no vocal-cord pitch, low volume)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

SAMPLE_RATE = 16000


def _highpass(audio: np.ndarray, cutoff_hz: float = 120.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Remove low-frequency rumble/hum/breath pops while keeping whisper formants."""
    if len(audio) < 32:
        return audio
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def extract_active_speech(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    frame_ms: int = 20,
    rel_thresh: float = 0.18,
) -> np.ndarray:
    """
    Keep only active-energy frames (used before speaker embedding so leading/trailing
    silence doesn't dilute the voiceprint vector).
    """
    if len(audio) < int(0.4 * sr):
        return audio
    frame_len = int(frame_ms * sr / 1000)
    n_frames = len(audio) // frame_len
    if n_frames < 5:
        return audio
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    top_k = max(1, int(0.25 * n_frames))
    ref = float(np.mean(np.sort(rms)[-top_k:]))
    if ref < 1e-6:
        return audio
    keep = rms >= (ref * rel_thresh)
    # Dilate by 1 frame on each side so consonant tails stay intact
    keep = np.convolve(keep.astype(np.int32), np.ones(3, dtype=np.int32), mode="same") > 0
    if int(np.sum(keep)) * frame_len < int(0.35 * sr):
        return audio
    return frames[keep].reshape(-1).astype(np.float32)


def prepare_whisper_audio(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_gain: float = 40.0,
    target_rms: float = 0.10,
    min_rms_floor: float = 0.0002,
) -> tuple[np.ndarray, dict]:
    """
    Clean and boost whispered audio for Whisper ASR without aggressive VAD drops.

    Returns (processed_float32_audio, stats_dict).
    """
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)

    # Remove DC offset
    audio = audio - float(np.mean(audio))
    raw_rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    raw_peak = float(np.max(np.abs(audio))) if len(audio) else 0.0

    # High-pass filter to remove desk/AC rumble & plosive pops
    filtered = _highpass(audio, cutoff_hz=120.0, sr=sr)

    # Compute active-frame RMS (top 40% energy frames) so pauses don't skew gain
    frame_len = int(0.02 * sr)  # 20ms
    if len(filtered) >= frame_len:
        n_frames = len(filtered) // frame_len
        frames = filtered[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        top_k = max(1, int(0.4 * len(frame_rms)))
        active_rms = float(np.mean(np.sort(frame_rms)[-top_k:]))
    else:
        active_rms = float(np.sqrt(np.mean(filtered ** 2))) if len(filtered) else 0.0

    is_silent = active_rms < min_rms_floor

    if is_silent:
        gain = 1.0
        out = filtered
    else:
        gain = min(max_gain, target_rms / max(active_rms, 1e-6))
        out = filtered * gain
        # Soft-limit peaks to avoid clipping distortion
        peak = float(np.max(np.abs(out)))
        if peak > 0.92:
            out = out * (0.92 / peak)

    stats = {
        "duration_s": round(len(out) / sr, 2),
        "raw_rms": round(raw_rms, 5),
        "raw_peak": round(raw_peak, 5),
        "active_rms": round(active_rms, 5),
        "gain_applied": round(gain, 2),
        "is_silent": is_silent,
    }
    return out.astype(np.float32), stats
