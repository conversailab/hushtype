#!/usr/bin/env python3
"""
Guided 5-8 minute voiceprint enrollment for Whisper Dictate.
Captures BOTH your whispered voice (15 prompts) and normal voice (10 prompts),
plus optional background/other-voice samples to auto-calibrate the filter threshold.
Saves raw clips + transcripts in ~/whisper-dictate/data/enrollment/ (reusable for LoRA).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

from audio_prep import SAMPLE_RATE, prepare_whisper_audio
from voiceprint import PROFILE_PATH, VoiceprintGate

BASE_DIR = Path(__file__).resolve().parent
ENROLL_DIR = BASE_DIR / "data" / "enrollment"

WHISPER_PROMPTS = [
    # Everyday work & founder dictation
    "Can you check why this failed in production and send me the root cause?",
    "Let us batch all fixes tonight and do one clean release tomorrow morning.",
    "Keep it simple, fewest steps possible, and verify everything on real data first.",
    "Do not patch the symptom, find the root cause and fix the whole class.",
    "Send me the numbers first: total, passed, failed, and what is waiting on me.",
    "Schedule a quick sync at four thirty IST and share the notes beforehand.",
    "I want to test this locally before pushing anything to the main branch.",
    "Check the logs, compare a bad call against a good call, and tell me what changed.",
    "Pause that run for now and let me review the diff before it goes live.",
    "What is your view on this? Give me one clear recommendation, not a menu.",
    # Voiced vs unvoiced minimal pairs (key for whispered acoustics)
    "Please pack the back bag and put the big box on the desk.",
    "Time to check the dime, the tie, and the dye before dinner.",
    "Give the gold coat to the goat near the cold gate.",
    "Five fine vines vanished fast before the van arrived.",
    "Sip the zip, check the cheap jeep, and save the safe.",
]

NORMAL_PROMPTS = [
    "Hey, can you check the latest deployment logs and confirm everything is green?",
    "Let us ship one clean build tonight instead of multiple small releases.",
    "Make sure the customer gets a clear answer with no wrong information.",
    "Compare the latency numbers before and after the change and share a summary.",
    "Open the transcript history and copy the last message into Slack.",
    "We should focus on latency and accuracy before adding any new features.",
    "Keep the interface minimal so nobody has to read a manual to use it.",
    "Run five targeted tests first, check the results, and then decide next steps.",
    "Remind me to review the pull request after the evening standup.",
    "Everything looks solid, go ahead and take it live when traffic is low.",
]


def record_clip(prompt_msg: str, device: int | None = None) -> np.ndarray:
    frames: list[np.ndarray] = []

    def cb(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device, callback=cb):
        input(prompt_msg)

    return np.concatenate(frames, axis=0) if frames else np.zeros((0, 1), dtype=np.float32)


def collect_set(
    label: str,
    prompts: list[str],
    gate: VoiceprintGate,
    out_dir: Path,
    device: int | None,
) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    meta_path = out_dir / "metadata.jsonl"

    print(f"\n{'=' * 60}")
    print(f"PART: {label.upper()} ({len(prompts)} short sentences)")
    print(f"{'=' * 60}")
    if label == "whisper":
        print("Speak in your normal WHISPER at the distance you plan to dictate.")
    else:
        print("Speak in your NORMAL relaxed voice.")
    print("Press [Enter] to start each clip, [Enter] again to stop. Type 'done' anytime to finish this part early.\n")

    # Auto-resume: load any clips already saved on disk for this mode
    for i, text in enumerate(prompts, 1):
        fname = f"{label}_{i:02d}.wav"
        existing_wav = out_dir / fname
        if existing_wav.exists():
            sr_in, wav_in = wavfile.read(existing_wav)
            raw_f = wav_in.astype(np.float32) / 32767.0
            proc, _ = prepare_whisper_audio(raw_f, sr=sr_in)
            vec = gate.embed(proc, sr=sr_in)
            if vec is not None:
                print(f"[{label} {i}/{len(prompts)}]  ✅ Already recorded ({fname}): \"{text}\"")
                action = input("   [Enter]=keep | r=redo | done=next part: ").strip().lower()
                if action == "done":
                    embeddings.append(vec)
                    break
                if action != "r":
                    embeddings.append(vec)
                    continue

        print(f"[{label} {i}/{len(prompts)}]  \"{text}\"")
        cmd = input("   [Enter]=record | s=skip | done=next part: ").strip().lower()
        if cmd == "done":
            break
        if cmd == "s":
            continue

        while True:
            raw = record_clip("   🔴 Recording... press [Enter] to stop ", device=device)
            proc, stats = prepare_whisper_audio(raw, sr=SAMPLE_RATE)
            vec = gate.embed(proc, sr=SAMPLE_RATE)
            if stats["is_silent"] or vec is None:
                print(f"   ⚠️ Too quiet/short ({stats['duration_s']}s, rms={stats['raw_rms']}). Let's retry.")
                retry = input("   [Enter]=retry | s=skip: ").strip().lower()
                if retry == "s":
                    break
                continue

            print(f"   Captured {stats['duration_s']}s (gain {stats['gain_applied']}x)")
            choice = input("   [Enter]=keep | r=redo | s=skip: ").strip().lower()
            if choice == "r":
                continue
            if choice == "s":
                break

            mono = raw.mean(axis=1) if raw.ndim > 1 else raw
            wavfile.write(existing_wav, SAMPLE_RATE, (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16))
            with meta_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"file_name": fname, "mode": label, "transcription": text, "stats": stats},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            embeddings.append(vec)
            print(f"   ✅ Saved {fname}")
            break

    return embeddings


def leave_one_out_scores(vecs: list[np.ndarray]) -> list[float]:
    if len(vecs) < 2:
        return []
    mat = np.stack(vecs, axis=0)
    scores = []
    for i in range(len(vecs)):
        others = np.delete(mat, i, axis=0)
        sims = others @ vecs[i]
        top_k = np.sort(sims)[-min(3, len(sims)) :]
        scores.append(float(np.mean(top_k)))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll your whispered + normal voiceprint")
    parser.add_argument("--device", type=int, default=None, help="Input device index")
    parser.add_argument("--quick", action="store_true", help="Quick mode (5 whisper + 5 normal prompts)")
    args = parser.parse_args()

    ENROLL_DIR.mkdir(parents=True, exist_ok=True)
    print("Initializing local WeSpeaker ResNet34 voiceprint model...")
    gate = VoiceprintGate()

    w_prompts = WHISPER_PROMPTS[:5] if args.quick else WHISPER_PROMPTS
    n_prompts = NORMAL_PROMPTS[:5] if args.quick else NORMAL_PROMPTS

    whisper_vecs = collect_set("whisper", w_prompts, gate, ENROLL_DIR, args.device)
    normal_vecs = collect_set("normal", n_prompts, gate, ENROLL_DIR, args.device)

    if not whisper_vecs and not normal_vecs:
        print("\nNo clips recorded. Enrollment cancelled.")
        return

    # Optional negative/background calibration
    bg_scores: list[float] = []
    print(f"\n{'=' * 60}")
    print("PART 3 (OPTIONAL): BACKGROUND / OTHER VOICE CALIBRATION")
    print(f"{'=' * 60}")
    print("Play a 5-second YouTube video / podcast or let someone else talk nearby so we can")
    print("measure how strongly your voiceprint rejects other voices.")
    do_bg = input("Record a 5s background/other-voice clip? [y/N]: ").strip().lower()
    if do_bg == "y":
        # Temporarily load enrolled templates into gate to score background
        gate.whisper_templates = np.stack(whisper_vecs, axis=0) if whisper_vecs else None
        gate.normal_templates = np.stack(normal_vecs, axis=0) if normal_vecs else None
        gate.loaded = True
        for k in range(1, 3):
            cmd = input(f"   Clip {k}/2 — press [Enter] to record background/other voice (or 'done'): ").strip().lower()
            if cmd == "done":
                break
            raw = record_clip("   🔴 Recording background... press [Enter] to stop ", device=args.device)
            proc, _ = prepare_whisper_audio(raw, sr=SAMPLE_RATE)
            vec = gate.embed(proc, sr=SAMPLE_RATE)
            if vec is not None:
                sc = gate.similarity(vec)
                bg_scores.append(sc)
                print(f"   Background similarity score: {sc:.3f} (lower is better)")

    # Auto-calibrate threshold from real self-match vs background scores
    w_loo = leave_one_out_scores(whisper_vecs)
    n_loo = leave_one_out_scores(normal_vecs)
    all_self = w_loo + n_loo

    if all_self:
        p10_self = float(np.percentile(all_self, 10))
        if bg_scores:
            max_bg = max(bg_scores)
            # Place threshold cleanly between max background and 10th-percentile self-match
            threshold = round(max(0.30, min(0.70, (p10_self + max_bg) / 2.0)), 3)
        else:
            # Conservative threshold below your 10th-percentile self-match
            threshold = round(max(0.32, min(0.65, p10_self - 0.12)), 3)
    else:
        threshold = 0.42

    save_kwargs = {"threshold": np.array(threshold, dtype=np.float32)}
    if whisper_vecs:
        save_kwargs["whisper_templates"] = np.stack(whisper_vecs, axis=0)
    if normal_vecs:
        save_kwargs["normal_templates"] = np.stack(normal_vecs, axis=0)

    np.savez(PROFILE_PATH, **save_kwargs)

    print(f"\n{'=' * 60}")
    print("✅ VOICEPRINT ENROLLED!")
    print(f"{'=' * 60}")
    print(f"Profile saved:     {PROFILE_PATH}")
    print(f"Whisper clips:     {len(whisper_vecs)}" + (f" (avg self-match {np.mean(w_loo):.3f}, min {np.min(w_loo):.3f})" if w_loo else ""))
    print(f"Normal clips:      {len(normal_vecs)}" + (f" (avg self-match {np.mean(n_loo):.3f}, min {np.min(n_loo):.3f})" if n_loo else ""))
    if bg_scores:
        print(f"Background clips:  {len(bg_scores)} (max score {max(bg_scores):.3f})")
    print(f"Calibrated cutoff: {threshold:.3f}")
    print("\nYour menu-bar app (whisper-app) will now automatically use this voiceprint!")


if __name__ == "__main__":
    main()
