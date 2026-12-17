#!/usr/bin/env python3
"""
Record personal whispered-speech clips for Parakeet-TDT-0.6B personal fine-tuning.
50 tailored prompts covering common engineering vocabulary + whispered unvoiced consonant pairs
voiced/unvoiced pairs (trying/drawing, patch/match, pack/back, etc.).

Saves 16 kHz mono WAVs + metadata.jsonl in ~/whisper-dictate/data/dataset/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

from audio_prep import SAMPLE_RATE, prepare_whisper_audio

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data" / "dataset"

STARTER_PROMPTS = [
    # General developer & engineering vocabulary
    "We need a fast local alternative to Deepgram at least for English calls.",
    "Can you put Deepgram into ADK and share the results in the lead session?",
    "How are we doing right now with Google ADK, and why not a normal LLM call?",
    "Run the local benchmark tonight and compare latency against the cloud baseline.",
    "Check production error rates first before touching any demo branches.",
    "Can you send this update to Sam, Maya, and Rohan before standup?",
    "Compare streaming inference against batch decoding on real recordings and check latency.",
    "Let us test vnext on dev first and keep v51 frozen with zero net line growth.",
    "Why did the webhook handler miss the retry header on that live request?",
    "Run the full benchmark tonight and prove it works on real recordings.",
    "Check why the timeout and rate-limit cases failed in the latest eval round.",
    "Push the changes to staging box three and run the twenty-eight case regression suite.",
    "Turn on scale-to-zero for dev endpoints and check our cloud usage.",
    "Can you check why the pipeline is taking longer on this multi-step workflow?",
    "Review the YAML spec diff for Elivaas and BeyondSchool before merging the PR.",
    "Check if the multilingual model handles proper names better than the English baseline.",
    "Ask Alex and Priya to verify the latest staging build on dev.",
    "Pull the latest notes from claude-memory and platform-plan before starting.",
    "Check the WhatsApp webhook logs and verify why the callback dropped.",
    "Run five targeted voice-to-voice calls with Mithi v2 and Charvi first.",
    # Voiced vs unvoiced whisper pairs (trying/drawing, patch/match, pack/back, time/dime, coat/goat)
    "I am trying a few sentences, not drawing anything on the screen right now.",
    "Do not patch the symptom, match the root cause and fix the whole class.",
    "Please pack the back bag and put the big box beside the desk.",
    "Check the time and the dime before the tie and the dye dry.",
    "Give the gold coat to the goat waiting near the cold gate.",
    "Five fine vines vanished fast before the van even arrived.",
    "Sip the zip, check the cheap jeep, and save the safe key.",
    "Keep the cap on the cab and tap the tab twice to stop.",
    "Tell the team to test the best desk setup before ten.",
    "Read the red lead note and check the dead end count.",
    # Natural founder dictation & commands
    "Check the last transcript and tell me why it missed Deepgram.",
    "This is working much faster now, can we make the accuracy even better?",
    "Stop patching symptoms and redesign the whole pipeline cleanly.",
    "Give me the numbers first: total, passed, failed, and what is blocked on me.",
    "Do not run a third round without a new idea, read the failed calls first.",
    "Keep the UI minimal so nobody has to read a manual to start or stop.",
    "Pause that background job for now and show me the exact diff.",
    "What is your view on this? Recommend one clear path instead of a menu.",
    "Schedule a quick review at four thirty IST and share the recordings beforehand.",
    "Make sure live traffic is never slowed down by overnight test runs.",
    "Verify the fix on real recordings before saying it is ready for release.",
    "Batch all small fixes tonight and ship one clean release tomorrow morning.",
    "Check if the voiceprint filter dropped my voice because of background noise.",
    "Why did latency jump from five hundred milliseconds to two seconds?",
    "Compare the bad call against a good call and trace the wrong data back.",
    "Keep everything local and offline so it works fast without cloud APIs.",
    "Add my recent project terms into the vocabulary list automatically.",
    "Check if STT, TTS, VAD, and EOT thresholds match live production settings.",
    "Share a two-line summary of what is live, what is pending, and what waits on me.",
    "Everything looks solid, go ahead and take it live when traffic is low.",
]


def load_existing_prompts(meta_path: Path) -> set[str]:
    if not meta_path.exists():
        return set()
    done = set()
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                done.add(json.loads(line)["transcription"])
            except Exception:
                pass
    return done


class PersistentRecorder:
    """Keep a single CoreAudio stream open across all clips to avoid macOS PortAudio close deadlocks."""

    def __init__(self, device: int | None = None) -> None:
        self.frames: list[np.ndarray] = []
        self.active = False
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=device,
            callback=self._cb,
        )

    def _cb(self, indata, frame_count, time_info, status):
        if self.active:
            self.frames.append(indata.copy())

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self, *args):
        try:
            self.stream.abort()
            self.stream.close()
        except Exception:
            pass

    def record_clip(self) -> np.ndarray:
        self.frames = []
        self.active = True
        try:
            input("   🔴 Whisper now... press [Enter] when done ")
        finally:
            self.active = False
        return np.concatenate(self.frames, axis=0) if self.frames else np.zeros((0, 1), dtype="float32")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record whispered speech clips for Parakeet fine-tuning")
    parser.add_argument("--device", type=int, default=None, help="Input device index")
    parser.add_argument("--freeform", action="store_true", help="Type your own sentence before each whisper")
    args = parser.parse_args()

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = DATASET_DIR / "metadata.jsonl"
    done = load_existing_prompts(meta_path)
    idx = len(done) + 1

    prompts = [] if args.freeform else [p for p in STARTER_PROMPTS if p not in done]
    total_target = len(done) + len(prompts)
    print(f"Dataset folder: {DATASET_DIR} ({len(done)} already recorded, {len(prompts)} remaining)")
    print("Tip: Whisper naturally at your real dictation distance. Type 'q' to stop anytime.\n")

    with PersistentRecorder(args.device) as rec:
        while True:
            if args.freeform or not prompts:
                text = input(f"\n[{idx}] Type sentence to whisper (or 'q' to quit): ").strip()
                if not text or text.lower() == "q":
                    break
            else:
                text = prompts.pop(0)
                print(f"\n[{idx}/{total_target}] Read in a whisper:\n    \"{text}\"")
                cmd = input("   [Enter]=start | s=skip | q=quit: ").strip().lower()
                if cmd == "q":
                    break
                if cmd == "s":
                    continue

            raw = rec.record_clip()
            _, stats = prepare_whisper_audio(raw, sr=SAMPLE_RATE, max_gain=40.0)
            print(
                f"   Captured {stats['duration_s']}s | raw_rms={stats['raw_rms']} | "
                f"{'⚠️ VERY QUIET' if stats['is_silent'] else 'OK'}"
            )
            keep = input("   [Enter]=keep | r=redo | s=skip: ").strip().lower()
            if keep == "r":
                if not args.freeform:
                    prompts.insert(0, text)
                continue
            if keep == "s":
                continue

            fname = f"clip_{idx:04d}.wav"
            mono = raw.mean(axis=1) if raw.ndim > 1 else raw
            wavfile.write(DATASET_DIR / fname, SAMPLE_RATE, (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16))
            with meta_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"file_name": fname, "transcription": text, "stats": stats}, ensure_ascii=False) + "\n")
            print(f"   ✅ Saved {fname}")
            idx += 1

    print(f"\nDone! Total clips in {DATASET_DIR}: {idx - 1}")


if __name__ == "__main__":
    main()
