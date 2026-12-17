#!/usr/bin/env python3
"""
Handy-inspired macOS Menu-Bar App for Whispered Speech Dictation.

Features:
- Menu-bar status icon (🎙️ idle, 🔴 listening, ⏳ transcribing) — no Terminal needed
- Floating non-focus-stealing HUD pill (bottom-center of screen)
- Smart Hybrid Shortcut (Right Option):
    * Quick tap (<0.35s) -> Toggle mode (tap once to start, tap again to stop & paste)
    * Hold (>0.35s)      -> Push-to-talk mode (release to stop & paste)
- Local SQLite transcript history (history.db) + clickable Recent Transcripts + searchable HTML viewer
- Local Voiceprint Filter (WeSpeaker ResNet34 ONNX) — drops other people's voices in noisy rooms
- Auto-start on login toggle (macOS LaunchAgent)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import mlx_whisper
import numpy as np
import rumps
import sounddevice as sd
from AppKit import (
    NSBackingStoreBuffered,
    NSColor,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSTextAlignmentCenter,
    NSTextField,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorStationary,
)
from Foundation import NSObject
from PyObjCTools import AppHelper
from pynput import keyboard
from scipy.io import wavfile

from audio_prep import SAMPLE_RATE, prepare_whisper_audio
from context_vocab import build_whisper_prompt, get_screen_context_terms, load_static_vocab
from denoiser import NeuralDenoiser
from history_db import AUDIO_DIR, export_html, get_recent, init_db, save_transcript
from parakeet_engine import ParakeetEngine
from post_clean import clean_transcript
from voiceprint import PROFILE_PATH, VoiceprintGate

BASE_DIR = Path(__file__).resolve().parent
MODEL_PARAKEET = "parakeet-tdt-0.6b-v2-int8"
MODEL_BEST = "mlx-community/whisper-large-v3-turbo"
MODEL_CYCLE = [MODEL_PARAKEET, MODEL_BEST]
DEFAULT_MODEL = MODEL_PARAKEET
VOCAB_FILE = BASE_DIR / "vocab.txt"
SETTINGS_FILE = BASE_DIR / "settings.json"
PID_FILE = Path("/tmp/hushtype.pid")
LAUNCH_AGENT = Path.home() / "Library" / "LaunchAgents" / "com.conversailabs.hushtype.plist"

HOLD_THRESHOLD_S = 0.35
MAC_ACTION_PREFIX_RE = re.compile(
    r"^(?:(?:uh|um|okay|ok|hey|hi|hello|here|hear)\s+)*(?:mac|mek|mack|max|meg)[\s,:-]+(.+)$",
    re.IGNORECASE,
)
WAKE_ACTION_RE = re.compile(
    r"\b(?:hey|hello|hi|okay|ok|here|hear|him|a|ay)[\s,-]+(?:mac|mek|mack|max|meg)\b",
    re.IGNORECASE,
)
WAKE_DICTATE_RE = re.compile(
    r"\b(?:(?:hey|hello|hi|okay|ok|here|hear|a|ay)[\s,-]+(?:type|whisper)|hate[\s-]+hype|start\s+typing)\b",
    re.IGNORECASE,
)
STRIP_DICTATE_WAKE_RE = re.compile(
    r"^(?:.*?\b(?:(?:hey|hello|hi|okay|ok|here|hear|a|ay)[\s,-]+(?:type|whisper)|hate[\s-]+hype|start\s+typing)[\s,:-]*)",
    re.IGNORECASE,
)
END_WORD_RE = re.compile(r"[\s,.-]*\bover[.!?,\s]*$", re.IGNORECASE)

HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "you",
    "you.",
    "bye",
    "bye.",
    "mbc",
    "...",
    "…",
}


def play_sound(name: str, volume: float = 0.20) -> None:
    path = f"/System/Library/Sounds/{name}.aiff"
    if os.path.exists(path):
        subprocess.Popen(["afplay", "-v", str(volume), path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_vocab_prompt() -> str | None:
    if not VOCAB_FILE.exists():
        return None
    words = [
        line.strip()
        for line in VOCAB_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return ("Vocabulary: " + ", ".join(words) + ".") if words else None


def paste_text(text: str) -> None:
    prev_clip = subprocess.run(["pbpaste"], capture_output=True).stdout
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
    subprocess.run(
        ["osascript", "-e", 'tell application "System Events" to keystroke "v" using {command down}'],
        check=False,
    )

    def _restore() -> None:
        time.sleep(0.25)
        subprocess.run(["pbcopy"], input=prev_clip, check=False)

    threading.Thread(target=_restore, daemon=True).start()


class FloatingHUD:
    """Tiny non-focus-stealing floating pill at bottom-center of screen (like Handy)."""

    def __init__(self) -> None:
        self.panel = None
        self.label = None
        self._hide_timer: threading.Timer | None = None

    def _ensure_panel(self) -> None:
        if self.panel is not None:
            return
        screen = NSScreen.mainScreen().frame()
        w, h = 520, 44
        x = (screen.size.width - w) / 2.0
        y = 72.0

        # Non-activating borderless floating panel (never steals focus from your active app)
        style_mask = (1 << 7) | 0  # NSWindowStyleMaskNonactivatingPanel | Borderless
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, w, h),
            style_mask,
            NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(25)  # Floating above normal windows
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.colorWithCalibratedRed_green_blue_alpha_(0.08, 0.08, 0.10, 0.92))
        panel.setHasShadow_(True)
        panel.setIgnoresMouseEvents_(True)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary
        )
        content = panel.contentView()
        content.setWantsLayer_(True)
        content.layer().setCornerRadius_(22.0)
        content.layer().setMasksToBounds_(True)

        label = NSTextField.alloc().initWithFrame_(NSMakeRect(16, 11, w - 32, 22))
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setEditable_(False)
        label.setSelectable_(False)
        label.setAlignment_(NSTextAlignmentCenter)
        label.setFont_(NSFont.systemFontOfSize_weight_(13.5, 0.23))
        label.setTextColor_(NSColor.whiteColor())
        content.addSubview_(label)

        self.panel = panel
        self.label = label

    def show(self, text: str, auto_hide_s: float | None = None) -> None:
        if self._hide_timer:
            self._hide_timer.cancel()
            self._hide_timer = None

        def _do() -> None:
            self._ensure_panel()
            self.label.setStringValue_(text)
            self.panel.orderFrontRegardless()

        AppHelper.callAfter(_do)

        if auto_hide_s is not None:
            self._hide_timer = threading.Timer(auto_hide_s, self.hide)
            self._hide_timer.daemon = True
            self._hide_timer.start()

    def hide(self) -> None:
        def _do() -> None:
            if self.panel is not None:
                self.panel.orderOut_(None)

        AppHelper.callAfter(_do)


class WhisperMenuApp(rumps.App):
    def __init__(self) -> None:
        self._enforce_single_instance()
        super().__init__("🎙️", quit_button=None)
        init_db()
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)

        self.current_model = DEFAULT_MODEL
        self.parakeet: ParakeetEngine | None = None
        self.context_vocab_enabled = True
        self.cached_screen_terms: list[str] = []
        self.cached_prompt: str | None = build_whisper_prompt(include_screen=False)
        self.model_ready = False
        self.recording = False
        self.record_mode = "dictate"  # "dictate" or "action"
        self.hands_free_enabled = False
        self.hands_free_active = False
        self.mac_actions_enabled = False  # OFF by default: pure text dictation (enable in menu bar anytime)
        self.record_start_ts = 0.0
        self.ring_buf: deque[np.ndarray] = deque(maxlen=64)  # 64 * 1024 = ~4.1s rolling audio for wake word
        self.busy = False
        self.toggle_active = False
        self.active_key = None
        self.key_down_ts = 0.0
        self.key_is_down = False
        self.frames: list[np.ndarray] = []
        self.lock = threading.Lock()
        self.mlx_lock = threading.Lock()
        self.hud = FloatingHUD()

        # Voiceprint gate + optional neural denoiser (OFF by default: denoisers strip unvoiced whisper consonants)
        self.denoiser: NeuralDenoiser | None = None
        self.denoise_enabled = False
        self.vp_gate: VoiceprintGate | None = None
        self.vp_enabled = PROFILE_PATH.exists()
        self.last_vp_score: float | None = None
        self._load_settings()

        # Build menu
        self.status_item = rumps.MenuItem("Loading model...")
        self.toggle_item = rumps.MenuItem("Start Recording (Right ⌥)", callback=self.on_menu_toggle)
        self.model_item = rumps.MenuItem(self._model_label(), callback=self.on_toggle_model)
        self.hf_item = rumps.MenuItem(self._hf_label(), callback=self.on_toggle_hands_free)
        self.ctx_item = rumps.MenuItem(self._ctx_label(), callback=self.on_toggle_ctx)
        self.denoise_item = rumps.MenuItem(self._denoise_label(), callback=self.on_toggle_denoise)
        self.vp_item = rumps.MenuItem(self._vp_label(), callback=self.on_toggle_vp)
        self.recent_menu = rumps.MenuItem("Recent Transcripts")
        self.history_item = rumps.MenuItem("Open Full History...", callback=self.on_open_history)
        self.review_item = rumps.MenuItem("Record 40 Whisper Clips (Personal Fine-Tune)...", callback=self.on_open_review)
        self.enroll_item = rumps.MenuItem("Enroll Voiceprint (Terminal)...", callback=self.on_open_enroll)
        self.vocab_item = rumps.MenuItem("Edit Vocabulary...", callback=self.on_open_vocab)
        self.login_item = rumps.MenuItem(self._login_label(), callback=self.on_toggle_login)
        self.quit_item = rumps.MenuItem("Quit HushType", callback=self.on_quit)

        self.menu = [
            self.status_item,
            self.toggle_item,
            self.hf_item,
            None,
            self.recent_menu,
            self.history_item,
            self.review_item,
            None,
            self.model_item,
            self.ctx_item,
            self.denoise_item,
            self.vp_item,
            self.enroll_item,
            self.vocab_item,
            self.login_item,
            None,
            self.quit_item,
        ]
        self._refresh_recent_menu()

        # Background init: warm up MLX + load voiceprint + start audio & hotkey listeners
        threading.Thread(target=self._bootstrap, daemon=True).start()

    def _load_settings(self) -> None:
        if not SETTINGS_FILE.exists():
            return
        try:
            cfg = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if cfg.get("current_model") in MODEL_CYCLE:
                self.current_model = cfg["current_model"]
            if isinstance(cfg.get("context_vocab_enabled"), bool):
                self.context_vocab_enabled = cfg["context_vocab_enabled"]
            if isinstance(cfg.get("mac_actions_enabled"), bool):
                self.mac_actions_enabled = cfg["mac_actions_enabled"]
            if isinstance(cfg.get("denoise_enabled"), bool):
                self.denoise_enabled = cfg["denoise_enabled"]
            if isinstance(cfg.get("vp_enabled"), bool) and PROFILE_PATH.exists():
                self.vp_enabled = cfg["vp_enabled"]
        except Exception:
            pass

    def _save_settings(self) -> None:
        try:
            cfg = {
                "current_model": self.current_model,
                "context_vocab_enabled": self.context_vocab_enabled,
                "mac_actions_enabled": self.mac_actions_enabled,
                "denoise_enabled": self.denoise_enabled,
                "vp_enabled": self.vp_enabled,
            }
            SETTINGS_FILE.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _enforce_single_instance() -> None:
        my_pid = os.getpid()
        if PID_FILE.exists():
            try:
                old_pid = int(PID_FILE.read_text().strip())
                if old_pid != my_pid:
                    os.kill(old_pid, 15)
                    time.sleep(0.25)
            except Exception:
                pass
        PID_FILE.write_text(str(my_pid), encoding="utf-8")

    def _model_label(self) -> str:
        name = "Parakeet-FT fp32 (~0.45s, your voice)" if self.current_model == MODEL_PARAKEET else "Whisper Turbo (~2.5s)"
        return f"Model: {name}"

    def _hf_label(self) -> str:
        return f"Hands-Free ('Hey Type'): {'ON' if self.hands_free_enabled else 'OFF'}"

    def _actions_label(self) -> str:
        return f"Mac Computer-Use ('Mac, ...'): {'ON' if self.mac_actions_enabled else 'OFF'}"

    def _ctx_label(self) -> str:
        return f"Context-Aware Vocab: {'ON' if self.context_vocab_enabled else 'OFF'}"

    def _denoise_label(self) -> str:
        return f"Noise Canceller (GTCRN): {'ON' if self.denoise_enabled else 'OFF'}"

    def _vp_label(self) -> str:
        if not PROFILE_PATH.exists():
            return "Voiceprint Filter: Not Enrolled"
        state = "ON" if self.vp_enabled else "OFF"
        sc = f" (last: {self.last_vp_score:.2f})" if self.last_vp_score is not None else ""
        return f"Voiceprint Filter: {state}{sc}"

    def _login_label(self) -> str:
        return f"Launch at Login: {'ON' if LAUNCH_AGENT.exists() else 'OFF'}"

    def _set_title(self, icon: str) -> None:
        AppHelper.callAfter(setattr, self, "title", icon)

    def _set_status(self, text: str) -> None:
        AppHelper.callAfter(setattr, self.status_item, "title", text)

    def _refresh_recent_menu(self) -> None:
        def _do() -> None:
            if self.recent_menu._menu is not None:
                self.recent_menu.clear()
            rows = get_recent(limit=10)
            if not rows:
                self.recent_menu.add(rumps.MenuItem("(No transcripts yet)"))
                return
            for r in rows:
                preview = r["text"].replace("\n", " ")
                if len(preview) > 52:
                    preview = preview[:52] + "…"
                item = rumps.MenuItem(preview, callback=self._make_copy_cb(r["text"]))
                self.recent_menu.add(item)

        AppHelper.callAfter(_do)

    def _make_copy_cb(self, text: str):
        def _cb(_sender) -> None:
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)
            self.hud.show("📋 Copied to clipboard", auto_hide_s=1.2)

        return _cb

    def _bootstrap(self) -> None:
        try:
            self.hud.show("⏳ Loading Parakeet 0.6B...")
            with self.mlx_lock:
                if self.current_model == MODEL_PARAKEET:
                    self.parakeet = ParakeetEngine(num_threads=4)
                    self.parakeet.transcribe(np.zeros(8000, dtype=np.float32), sr=SAMPLE_RATE)
                else:
                    mlx_whisper.transcribe(
                        np.zeros(8000, dtype=np.float32),
                        path_or_hf_repo=self.current_model,
                        language="en",
                        condition_on_previous_text=False,
                        temperature=0.0,
                    )

            # Load neural denoiser (GTCRN ~520 KB)
            try:
                self.denoiser = NeuralDenoiser()
            except Exception as de:
                print(f"[DENOISER_INIT_WARN] {de}", flush=True)
                self.denoiser = None

            # Load voiceprint gate if enrolled
            if PROFILE_PATH.exists():
                self.vp_gate = VoiceprintGate()
                self.vp_enabled = self.vp_gate.loaded

            self.model_ready = True
            self._set_status("Ready — Tap or Hold Right ⌥")
            AppHelper.callAfter(setattr, self.vp_item, "title", self._vp_label())
            self.hud.show("🎙️ HushType Ready", auto_hide_s=1.4)

            # Start continuous mic stream + global hotkey listener (blocksize=1024 -> ~64ms chunks, 70x lower CPU)
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=1024,
                callback=self._audio_callback,
            )
            self.stream.start()

            self.listener = keyboard.Listener(on_press=self._on_key_press, on_release=self._on_key_release)
            self.listener.daemon = True
            self.listener.start()

            # Background hands-free wake-word watcher (sleeps cleanly when OFF)
            threading.Thread(target=self._hands_free_loop, daemon=True).start()
        except Exception as e:
            self._set_status(f"Startup error: {e}")
            self.hud.show("⚠️ Check Terminal/Perms", auto_hide_s=3.0)

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        chunk = indata.copy()
        if self.hands_free_enabled:
            self.ring_buf.append(chunk)
        if self.recording:
            self.frames.append(chunk)

    def _hands_free_loop(self) -> None:
        """
        Always-listening wake-word loop (active only when Hands-Free Mode is ON).
        1) Checks voiceprint (~15ms) on rolling 2.2s audio so music/other voices never wake ASR.
        2) Runs Parakeet-FT (~0.15s) to detect 'Hey Mac' (action) or 'Hey Type' (dictate).
        3) While recording hands-free, auto-stops on end-word 'over' OR 1.8s silence (or 30s cap).
        """
        last_wake_ts = 0.0
        silent_ticks = 0
        while True:
            time.sleep(0.6)
            if not self.hands_free_enabled or not self.model_ready or self.busy:
                silent_ticks = 0
                continue

            # --- Case A: Currently recording hands-free -> check auto-stop ---
            if self.recording and self.hands_free_active:
                elapsed = time.perf_counter() - self.record_start_ts
                if elapsed >= 30.0:
                    self._stop_recording()
                    silent_ticks = 0
                    continue
                if elapsed < 1.5:
                    continue

                with self.lock:
                    # Collect trailing ~2.0s by sample count (never assume chunk size)
                    need_samples = int(2.0 * SAMPLE_RATE)
                    tail_chunks = []
                    got = 0
                    for ch in reversed(self.frames):
                        tail_chunks.append(ch)
                        got += len(ch)
                        if got >= need_samples:
                            break
                    tail_chunks.reverse()
                if not tail_chunks:
                    continue
                tail = np.concatenate(tail_chunks, axis=0)
                if len(tail) > int(2.0 * SAMPLE_RATE):
                    tail = tail[-int(2.0 * SAMPLE_RATE):]
                tail_proc, tail_stats = prepare_whisper_audio(tail, sr=SAMPLE_RATE, max_gain=40.0)

                # Auto-stop #1: 3.0s of silence (5 consecutive 0.6s silent ticks so 1-2s pauses don't cut you off)
                if tail_stats["raw_rms"] < 0.0005:
                    silent_ticks += 1
                    if silent_ticks >= 5:
                        silent_ticks = 0
                        self._stop_recording()
                        continue
                else:
                    silent_ticks = 0

                # Auto-stop #2: End word "over" spoken (works even with background music!)
                if len(tail_proc) >= int(0.8 * SAMPLE_RATE) and self.parakeet is not None:
                    if self.mlx_lock.acquire(blocking=False):
                        try:
                            tail_txt = self.parakeet.transcribe(tail_proc, sr=SAMPLE_RATE, hotwords=["over"])
                        except Exception:
                            tail_txt = ""
                        finally:
                            self.mlx_lock.release()
                        if END_WORD_RE.search(tail_txt):
                            silent_ticks = 0
                            self._stop_recording()
                continue

            # --- Case B: Idle -> listen for wake word every ~1.2s ---
            if self.recording or (time.perf_counter() - last_wake_ts) < 1.2:
                continue
            last_wake_ts = time.perf_counter()

            buf_chunks = list(self.ring_buf)
            if not buf_chunks:
                continue
            raw_win = np.concatenate(buf_chunks, axis=0)
            if len(raw_win) < int(1.0 * SAMPLE_RATE):
                continue
            if len(raw_win) > int(2.4 * SAMPLE_RATE):
                raw_win = raw_win[-int(2.4 * SAMPLE_RATE):]

            proc_win, stats_win = prepare_whisper_audio(raw_win, sr=SAMPLE_RATE, max_gain=40.0)
            if stats_win["is_silent"]:
                continue

            if self.parakeet is None:
                continue
            if not self.mlx_lock.acquire(blocking=False):
                continue
            try:
                wake_txt = self.parakeet.transcribe(proc_win, sr=SAMPLE_RATE, hotwords=["Hey Mac", "Hey Type", "start typing"])
            except Exception:
                wake_txt = ""
            finally:
                self.mlx_lock.release()

            if not wake_txt:
                continue
            print(f"[HF_HEARD] {wake_txt!r}", flush=True)

            if self.mac_actions_enabled and WAKE_ACTION_RE.search(wake_txt):
                print(f"[HF_WAKE action] {wake_txt!r}", flush=True)
                # Keep trailing 1.6s so words right after "Hey Mac" aren't lost
                seed = [raw_win[-int(1.6 * SAMPLE_RATE):]]
                self.ring_buf.clear()
                self._start_recording(mode="action", hands_free=True, seed_frames=seed)
            elif WAKE_DICTATE_RE.search(wake_txt):
                print(f"[HF_WAKE dictate] {wake_txt!r}", flush=True)
                seed = [raw_win[-int(1.6 * SAMPLE_RATE):]]
                self.ring_buf.clear()
                self._start_recording(mode="dictate", hands_free=True, seed_frames=seed)

    def _start_recording(
        self,
        mode: str = "dictate",
        hands_free: bool = False,
        seed_frames: list[np.ndarray] | None = None,
    ) -> None:
        with self.lock:
            if self.recording or self.busy or not self.model_ready:
                return
            self.frames = list(seed_frames) if seed_frames else []
            self.record_mode = mode
            self.hands_free_active = hands_free
            self.record_start_ts = time.perf_counter()
            self.recording = True
        play_sound("Tink", volume=0.18)
        self._set_title("🤖" if mode == "action" else "🔴")
        self._set_status("Listening (Hands-Free)..." if hands_free else "Listening...")
        AppHelper.callAfter(setattr, self.toggle_item, "title", "Stop Recording (Right ⌥)")
        if hands_free:
            lbl = "🤖 Listening (say 'over' or pause · Esc discard)" if mode == "action" else "🔴 Dictating (say 'over' or pause · Esc discard)"
            self.hud.show(lbl)
        else:
            self.hud.show("🤖 Whisper Mac command..." if mode == "action" else "🔴 Listening (whisper)...")
        # Refresh live screen/window context in background (0ms added latency)
        threading.Thread(target=self._refresh_context_prompt, daemon=True).start()

    def _refresh_context_prompt(self) -> None:
        if self.context_vocab_enabled:
            self.cached_screen_terms = get_screen_context_terms(max_terms=45, use_ocr=True)
        else:
            self.cached_screen_terms = []
        self.cached_prompt = build_whisper_prompt(include_screen=False)
        if self.cached_screen_terms:
            merged = self.cached_screen_terms[:30]
            base = self.cached_prompt or ""
            self.cached_prompt = ("Screen terms: " + ", ".join(merged) + ". " + base).strip()

    def _stop_recording(self) -> None:
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            self.toggle_active = False
            was_hf = self.hands_free_active
            self.hands_free_active = False
            mode = self.record_mode
            chunks = self.frames
            self.frames = []
            self.busy = True
        play_sound("Pop", volume=0.16)
        self._set_title("⏳")
        self._set_status("Transcribing...")
        AppHelper.callAfter(setattr, self.toggle_item, "title", "Start Recording (Right ⌥)")
        self.hud.show("⏳ Transcribing...")
        threading.Thread(target=self._process_chunks, args=(chunks, mode, was_hf), daemon=True).start()

    def _discard_recording(self) -> None:
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            self.toggle_active = False
            self.hands_free_active = False
            self.frames = []
        play_sound("Basso")
        self._set_title("👂" if self.hands_free_enabled else "🎙️")
        self._set_status("Ready — Tap or Hold Right ⌥")
        AppHelper.callAfter(setattr, self.toggle_item, "title", "Start Recording (Right ⌥)")
        self.hud.show("✖ Discarded", auto_hide_s=0.9)

    def _on_key_press(self, key) -> None:
        if key == keyboard.Key.esc and self.recording:
            self._discard_recording()
            return
        if key != keyboard.Key.alt_r:
            return
        if self.key_is_down:
            return  # Ignore macOS key repeat
        self.key_is_down = True
        self.key_down_ts = time.perf_counter()

        # If already recording via tap-toggle, a second tap stops it
        if self.recording and self.toggle_active:
            self._stop_recording()
            return

        if not self.recording and not self.busy:
            self._start_recording(mode="dictate")

    def _on_key_release(self, key) -> None:
        if key != keyboard.Key.alt_r:
            return
        self.key_is_down = False
        held_s = time.perf_counter() - self.key_down_ts

        if not self.recording:
            return

        if held_s < HOLD_THRESHOLD_S:
            # Quick tap -> stay in toggle mode until next tap!
            self.toggle_active = True
            self.hud.show("🔴 Recording (Right ⌥ stop · Esc discard)")
        else:
            # Long hold -> push-to-talk release -> stop now!
            self._stop_recording()

    def _process_chunks(self, chunks: list[np.ndarray], mode: str = "dictate", was_hands_free: bool = False) -> None:
        try:
            if not chunks:
                self.hud.hide()
                return
            raw = np.concatenate(chunks, axis=0)
            if len(raw) / SAMPLE_RATE < 0.25:
                self.hud.hide()
                return

            audio, stats = prepare_whisper_audio(raw, sr=SAMPLE_RATE, max_gain=40.0)
            if stats["is_silent"]:
                print(f"[SILENT] {stats}", flush=True)
                play_sound("Basso")
                self.hud.show("🔇 Too quiet", auto_hide_s=1.2)
                return

            # Neural denoising (GTCRN) before voiceprint + Whisper
            pre_denoise_audio = audio
            if self.denoise_enabled and self.denoiser is not None:
                audio = self.denoiser.denoise(audio, sr=SAMPLE_RATE)

            # Voiceprint filter (if enabled & enrolled)
            vp_score: float | None = None
            if self.vp_enabled and PROFILE_PATH.exists():
                if self.vp_gate is None:
                    self.vp_gate = VoiceprintGate()
                accepted, vp_score, filtered_audio = self.vp_gate.verify_and_filter(audio, sr=SAMPLE_RATE)
                # Fallback check on pre-denoised audio so denoiser can only help, never hurt a clean whisper
                if not accepted and self.denoise_enabled and self.denoiser is not None:
                    acc_raw, sc_raw, filt_raw = self.vp_gate.verify_and_filter(pre_denoise_audio, sr=SAMPLE_RATE)
                    if sc_raw > vp_score:
                        accepted, vp_score, filtered_audio = acc_raw, sc_raw, filt_raw
                audio = filtered_audio
                self.last_vp_score = vp_score
                AppHelper.callAfter(setattr, self.vp_item, "title", self._vp_label())
                if not accepted:
                    print(f"[REJECTED_VP] score={vp_score:.3f} thresh={self.vp_gate.threshold:.3f} {stats}", flush=True)
                    play_sound("Basso")
                    self.hud.show(f"🔇 Ignored (not your voice: {vp_score:.2f})", auto_hide_s=1.6)
                    return

            t0 = time.perf_counter()
            with self.mlx_lock:
                if self.current_model == MODEL_PARAKEET:
                    if self.parakeet is None:
                        self.parakeet = ParakeetEngine(num_threads=4)
                    # Pass top 35 cleanest live screen OCR terms + vocab.txt into Parakeet beam search
                    live_hw: list[str] = []
                    seen_hw: set[str] = set()
                    for term in list(self.cached_screen_terms[:30]) + load_static_vocab()[:20]:
                        low = term.lower()
                        if low not in seen_hw and len(term) >= 3:
                            seen_hw.add(low)
                            live_hw.append(term)
                    text = self.parakeet.transcribe(audio, sr=SAMPLE_RATE, hotwords=live_hw[:40])
                else:
                    result = mlx_whisper.transcribe(
                        audio,
                        path_or_hf_repo=self.current_model,
                        language="en",
                        initial_prompt=self.cached_prompt,
                        condition_on_previous_text=False,
                        no_speech_threshold=0.85,
                        compression_ratio_threshold=2.4,
                        temperature=0.0,
                        fp16=True,
                    )
                    text = (result.get("text") or "").strip()

            dt = time.perf_counter() - t0

            if not text or (text.lower() in HALLUCINATIONS and stats["raw_rms"] < 0.005):
                play_sound("Basso")
                self.hud.show("🔇 No speech detected", auto_hide_s=1.2)
                return

            # Fast (<2ms) local acronym + phonetic vocab cleanup using live OCR screen terms + vocab.txt
            text = clean_transcript(
                text,
                include_screen=self.context_vocab_enabled,
                extra_screen_terms=self.cached_screen_terms if self.context_vocab_enabled else None,
            )

            # Strip trailing "over" end-word and leading hands-free wake phrase if triggered hands-free
            if was_hands_free:
                text = END_WORD_RE.sub("", text).strip()
                if mode == "dictate":
                    text = STRIP_DICTATE_WAKE_RE.sub("", text).strip()
                if not text:
                    self.hud.hide()
                    return

            # Passively save raw 16kHz audio clip for future Parakeet fine-tuning
            audio_fname = f"{time.strftime('%Y%m%d_%H%M%S')}.wav"
            audio_out = AUDIO_DIR / audio_fname
            mono_raw = raw.mean(axis=1) if raw.ndim > 1 else raw
            wavfile.write(audio_out, SAMPLE_RATE, (np.clip(mono_raw, -1.0, 1.0) * 32767).astype(np.int16))

            # Save to SQLite history + paste
            save_transcript(
                text=text,
                duration_s=stats["duration_s"],
                transcribe_s=round(dt, 2),
                gain_applied=stats["gain_applied"],
                voiceprint_score=vp_score,
                audio_path=str(audio_out),
                model=self.current_model,
            )
            self._refresh_recent_menu()

            paste_text(text + " ")
            self.hud.show(f"✓ Pasted ({dt:.1f}s)", auto_hide_s=1.1)
        except Exception as e:
            play_sound("Basso")
            self.hud.show(f"❌ {str(e)[:28]}", auto_hide_s=2.5)
        finally:
            with self.lock:
                self.busy = False
            self._set_title("👂" if self.hands_free_enabled else "🎙️")
            self._set_status("Hands-Free ON · Right ⌥ works too" if self.hands_free_enabled else "Ready — Tap or Hold Right ⌥")

    # --- Menu callbacks ---
    def on_menu_toggle(self, _sender) -> None:
        if self.recording:
            self._stop_recording()
        else:
            self.toggle_active = True
            self._start_recording()

    def on_toggle_hands_free(self, _sender) -> None:
        self.hands_free_enabled = not self.hands_free_enabled
        self.ring_buf.clear()
        print(f"[HF_TOGGLE] hands_free_enabled={self.hands_free_enabled}", flush=True)
        play_sound("Ping" if self.hands_free_enabled else "Pop")
        self.hf_item.title = self._hf_label()
        if not self.recording and not self.busy:
            self._set_title("👂" if self.hands_free_enabled else "🎙️")
            self._set_status("Hands-Free ON · Right ⌥ works too" if self.hands_free_enabled else "Ready — Tap or Hold Right ⌥")
        self.hud.show(
            "👂 Hands-Free ON ('Hey Mac' / 'Hey Type')" if self.hands_free_enabled else "🎙️ Hands-Free OFF",
            auto_hide_s=1.8,
        )

    def on_toggle_actions(self, _sender) -> None:
        self.mac_actions_enabled = not self.mac_actions_enabled
        self._save_settings()
        self.actions_item.title = self._actions_label()
        self.hud.show(
            "🤖 Mac Computer-Use ON" if self.mac_actions_enabled else "📝 Dictation-Only Mode (Computer-Use OFF)",
            auto_hide_s=1.8,
        )

    def on_toggle_model(self, _sender) -> None:
        idx = MODEL_CYCLE.index(self.current_model) if self.current_model in MODEL_CYCLE else 0
        self.current_model = MODEL_CYCLE[(idx + 1) % len(MODEL_CYCLE)]
        self._save_settings()
        self.model_item.title = self._model_label()
        self.hud.show(f"⏳ Loading {self._model_label()}...")

        def _warm() -> None:
            with self.mlx_lock:
                if self.current_model == MODEL_PARAKEET:
                    if self.parakeet is None:
                        self.parakeet = ParakeetEngine(num_threads=4)
                    self.parakeet.transcribe(np.zeros(8000, dtype=np.float32), sr=SAMPLE_RATE)
                else:
                    mlx_whisper.transcribe(
                        np.zeros(8000, dtype=np.float32),
                        path_or_hf_repo=self.current_model,
                        language="en",
                        condition_on_previous_text=False,
                        temperature=0.0,
                    )
            self.hud.show(f"✓ {self._model_label()}", auto_hide_s=1.4)

        threading.Thread(target=_warm, daemon=True).start()

    def on_toggle_ctx(self, _sender) -> None:
        self.context_vocab_enabled = not self.context_vocab_enabled
        self._save_settings()
        self.ctx_item.title = self._ctx_label()

    def on_toggle_denoise(self, _sender) -> None:
        self.denoise_enabled = not self.denoise_enabled
        self._save_settings()
        if self.denoise_enabled and self.denoiser is None:
            try:
                self.denoiser = NeuralDenoiser()
            except Exception:
                pass
        self.denoise_item.title = self._denoise_label()

    def on_toggle_vp(self, _sender) -> None:
        if not PROFILE_PATH.exists():
            self.hud.show("Run whisper-enroll first", auto_hide_s=2.0)
            return
        self.vp_enabled = not self.vp_enabled
        self._save_settings()
        if self.vp_enabled:
            if self.vp_gate is None:
                self.vp_gate = VoiceprintGate()
            else:
                self.vp_gate.reload_profile()
        self.vp_item.title = self._vp_label()

    def on_open_history(self, _sender) -> None:
        out = export_html()
        subprocess.Popen(["open", str(out)])

    def on_open_review(self, _sender) -> None:
        script = 'tell application "Terminal" to do script "hushtype-record"'
        subprocess.Popen(["osascript", "-e", script])

    def on_open_enroll(self, _sender) -> None:
        script = 'tell application "Terminal" to do script "hushtype-enroll"'
        subprocess.Popen(["osascript", "-e", script])

    def on_open_vocab(self, _sender) -> None:
        subprocess.Popen(["open", "-e", str(VOCAB_FILE)])

    def on_toggle_login(self, _sender) -> None:
        if LAUNCH_AGENT.exists():
            subprocess.run(["launchctl", "unload", str(LAUNCH_AGENT)], check=False)
            LAUNCH_AGENT.unlink(missing_ok=True)
            self.hud.show("Launch at Login: OFF", auto_hide_s=1.5)
        else:
            LAUNCH_AGENT.parent.mkdir(parents=True, exist_ok=True)
            plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.conversailabs.hushtype</string>
  <key>ProgramArguments</key>
  <array>
    <string>{sys.executable}</string>
    <string>{BASE_DIR / "menubar_app.py"}</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><false/>
  <key>StandardOutPath</key><string>/tmp/whisper-dictate.log</string>
  <key>StandardErrorPath</key><string>/tmp/whisper-dictate.err</string>
</dict></plist>"""
            LAUNCH_AGENT.write_text(plist, encoding="utf-8")
            subprocess.run(["launchctl", "load", str(LAUNCH_AGENT)], check=False)
            self.hud.show("Launch at Login: ON", auto_hide_s=1.5)
        self.login_item.title = self._login_label()

    def on_quit(self, _sender) -> None:
        rumps.quit_application()


if __name__ == "__main__":
    WhisperMenuApp().run()
