# HushType 🎙️ — 100% Local Whispered-Speech Dictation for macOS

Dictate anywhere on your Apple Silicon Mac by **actually whispering softly** — in open offices, flights, or late at night. **100% local, offline, and free (AGPLv3).** Zero audio leaves your Mac. *(English-only for now · Apple Silicon macOS.)*

**Website & Personal Fine-Tuning Early Access:** **[conversailabs.com/hushtype](https://conversailabs.com/hushtype)** · Built by **[ConversAI Labs](https://conversailabs.com)**

![HushType Benchmark](assets/benchmark.png)

---

## Features
- **Sub-second local ASR:** Runs NVIDIA **Parakeet-TDT-0.6B-v2** locally via `sherpa-onnx` (~0.5–0.9s on MacBook Air, $0/mo).
- **Whisper acoustic frontend:** 120 Hz high-pass filter + adaptive gain (`up to 40x`) tuned for unvoiced whispered speech.
- **Live Screen-Context Hotwords (100% local):** Reads your active screen **in RAM only** via Apple Vision OCR (`VNRecognizeTextRequest`, Accurate mode) and boosts on-screen names/code directly in Parakeet's per-stream BPE hotwords. Zero screenshots saved, zero cloud calls.
- **Local Voiceprint Lock:** Optional `WeSpeaker ResNet34` speaker gate (`hushtype-enroll`) drops coworkers/TV and only types your voice.
- **`<2ms` Local Polish:** Strips fillers (`uh`, `um`, `you know`), handles self-corrections (`scratch that`, `sorry not X`), and collapses spaced acronyms with zero LLM latency.
- **Native Mac UX:** Menu-bar app + floating HUD pill, **Right `⌥ Option`** (tap to toggle or hold for push-to-talk), **`Esc`** to discard, subtle ticks, SQLite history, and Launch at Login.

---

## How HushType Compares Out of the Box

| Feature | **Handy** (OSS) | **Wispr Flow** ($15/mo) | **HushType** (Free Local App) |
| --- | --- | --- | --- |
| **100% Local & Offline** | Yes | No (cloud-only) | **Yes** |
| **Whisper Acoustic Frontend** (120 Hz HPF + 40x gain) | No | Cloud-only | **Yes (out of the box)** |
| **Live Screen OCR -> ASR Hotwords** (in RAM, 0 cloud) | No | Cloud AX only | **Yes (Apple Vision, out of the box)** |
| **Local Voiceprint Speaker Lock** (ignores coworkers/TV) | No | No | **Yes (WeSpeaker ONNX, out of the box)** |
| **`<2ms` Local Filler + Self-Correction Cleanup** | No | Cloud LLM | **Yes (out of the box)** |
| **Personal Acoustic Weight Fine-Tuning** | No | No (dictionary only) | **Early Access (`33.3%` -> `15.3%` WER)** |

---

## Quick Install (Apple Silicon macOS)

```bash
git clone https://github.com/conversailab/hushtype.git
cd hushtype
./install.sh
hushtype
```

Grant your Terminal app **Microphone**, **Accessibility**, **Input Monitoring**, and *(optional)* **Screen Recording** permissions when prompted.

---

## Personal Whisper Fine-Tuning (3 Simple Steps)

Standard speech models sit around ~30–33% WER on real whispers. Fine-tuning Parakeet on ~40 of your own whispers cuts errors in half (`33.3%` → **`15.3%`**) — and still runs 100% offline:

1. **Record 40 whispers locally (~5 min):** Run `hushtype-record` inside the free Mac app.
2. **Train your personal weights (~10 min):** Join Early Access at **[conversailabs.com/hushtype](https://conversailabs.com/hushtype)** — upload your 40 clips, we train your personal whisper weights on GPU, and **delete your raw audio immediately after training**.
3. **Run 100% offline forever:** Drop your downloaded weights into `~/hushtype/models/parakeet-personal-fp32/` and restart `hushtype` ($0/mo forever).

---

## License

Licensed under **AGPLv3** — free to audit and run locally on your Mac. For commercial licensing or enterprise voice AI, visit **[conversailabs.com](https://conversailabs.com)**.
