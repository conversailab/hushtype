# HushType 🎙️ — 100% Local Whispered-Speech Dictation for macOS (Apple Silicon)

Dictate anywhere on your Mac by **actually whispering softly** — in open offices, flights, shared rooms, or late at night. **100% local, offline, and free.** Zero audio leaves your Mac.

Built by the voice-AI team at **ConversAI Labs**.

---

## Why HushType?

Standard dictation tools expect full-volume conversational speech and stream your audio to the cloud ($12–$15/mo). **HushType** is engineered specifically for **unvoiced whispered speech** on Apple Silicon:

- **Sub-second local transcription:** Runs NVIDIA **Parakeet-TDT-0.6B-v2** locally via `sherpa-onnx` (~0.5–0.9s on MacBook Air, 100% offline).
- **Whisper acoustic frontend:** 120 Hz high-pass filter + adaptive gain normalization (`up to 40x`) tuned for soft airflow and unvoiced consonants.
- **Live Screen-Context Hotwords (100% local):** Reads your active screen **in RAM only** via Apple's Neural Engine Vision OCR (`VNRecognizeTextRequest`), skips menu/tab chrome, and injects up to 30 live on-screen terms + your `vocab.txt` directly into Parakeet's per-stream BPE hotwords. Zero screenshots saved to disk, zero cloud calls.
- **Local Voiceprint Lock:** Optional `WeSpeaker ResNet34` speaker verification gate (`hushtype-enroll`) drops background TV/coworkers and only transcribes *your* voice.
- **`<2ms` Local Cleanup (no LLM latency):** Strips fillers (`uh`, `um`, `you know`), handles explicit self-corrections (`sorry not X`, `scratch that`), collapses spaced acronyms (`A P I` → `API`), and fixes phonetic splits.
- **Clean Mac UX:** Menu-bar app + non-focus-stealing bottom HUD pill, **Right `⌥ Option`** (tap to toggle or hold for push-to-talk), **`Esc`** to discard, subtle audio ticks, SQLite history viewer, and Launch at Login.

---

## Personal Whisper Fine-Tuning (Benchmark)

Standard speech models struggle with **actual whispered speech** (typically 25–35% WER). Fine-tuning Parakeet-0.6B directly on a user's own whispers + background music noise cuts errors dramatically:

| Setup | Held-Out Whisper WER (10 unseen clips) | Heard-Clips Subset (7 clips) | Where it runs | Cost |
| --- | --- | --- | --- | --- |
| Cloud Dictation + 30 Dictionary Words (Wispr Flow) | — *(3 empty on soft audio)* | **30.9%** | Cloud | $12–$15/mo |
| Base Parakeet-TDT-0.6B (untuned) | **33.3%** | — | 100% Local | $0 |
| HushType Personal Fine-Tune **V1** (64 clips) | **22.7%** | — | 100% Local | $0/mo |
| HushType Personal Fine-Tune **V2** (97 clips + hotwords) | **16.9%** | — | 100% Local | $0/mo |
| **HushType Personal Fine-Tune V3** (198 clips + hotwords) | **15.3%** | **9.9%** | **100% Local** | **$0/mo** |

> **Early Access — 1-Click Personal Whisper Fine-Tuning:**
> Want your own personal whisper weights trained on ~40 of your whispers (deleted immediately after training)? Run `hushtype-record` to collect 40 clips (~5 min) and **[join the Early Access waitlist](mailto:founders@conversailabs.com?subject=HushType%20Personal%20Fine-Tuning%20Early%20Access)**.

---

## Quick Install (Apple Silicon macOS)

```bash
git clone https://github.com/conversailab/hushtype.git
cd hushtype
./install.sh
hushtype
```

### macOS Permissions (one-time)
Grant your Terminal app:
1. **Microphone** (to hear whispers)
2. **Accessibility** & **Input Monitoring** (for global `Right ⌥ Option` hotkey + auto-paste)
3. **Screen Recording** *(optional — only if you want local Apple Vision screen OCR hotwords)*

### Shortcuts
- **Tap `Right ⌥ Option`:** Start recording → tap again to stop & paste
- **Hold `Right ⌥ Option` (>0.35s):** Push-to-talk → release to paste
- **`Esc`:** Discard in-progress recording

---

## License

Licensed under **AGPLv3** — free to inspect, audit, and run locally on your Mac. Commercial redistribution/hosted services require an AGPLv3-compliant release or a commercial license from ConversAI Labs.
