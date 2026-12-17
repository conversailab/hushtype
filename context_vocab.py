"""
Live macOS context-aware vocabulary builder (~20ms, 100% local).
Reads the frontmost app, window title, and focused text/selection via macOS Accessibility
so Whisper automatically picks up names, files, and jargon from what you are working on.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VOCAB_FILE = BASE_DIR / "vocab.txt"
OCR_BIN = BASE_DIR / "screen_ocr"
TMP_OCR_BIN = Path("/tmp/screen_ocr")

# Common English stopwords & macOS/UI chrome we never waste hotword slots on
STOPWORDS = {
    "The", "This", "That", "These", "Those", "With", "From", "Into", "About",
    "Your", "Have", "Will", "Would", "Could", "Should", "There", "Their",
    "What", "When", "Where", "Which", "While", "After", "Before", "Under",
    "Over", "Just", "More", "Some", "Such", "Only", "Also", "Very", "Here",
    "Untitled", "Document", "Window", "Google", "Chrome", "Safari", "Terminal",
    "File", "Edit", "View", "History", "Bookmarks", "Profiles", "Tab", "Help",
    "Selection", "Go", "Run", "Format", "Tools", "Insert", "Search", "Close",
    "Cancel", "Save", "Open", "New", "Back", "Next", "Done", "Settings",
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    "AM", "PM", "IST", "UTC",
    "Ask", "All", "Read", "Later", "Free", "Daily", "Option", "Options", "Pool",
    "Business", "Admin", "Dashboard", "Lead", "Conversation", "Conversations",
    "Overview", "Hour", "Hours", "Test", "Plan", "Updated", "Review", "Pinned",
    "Panel", "Inbox", "Draft", "Drafts", "Sent", "More", "Less", "Addons",
    "Home", "Profile", "Account", "Notifications", "Messages", "Chats", "Active",
    "Recent", "Today", "Yesterday", "Week", "Month", "Year", "Status", "Ready",
}

TERM_RE = re.compile(
    r"\b(?:"
    r"[A-Z][a-z]{3,}(?:[A-Z][a-z0-9]+)*"  # Clean proper nouns / CamelCase (GitHub, Kubernetes, TypeScript)
    r"|[A-Z]{2,6}"                         # Clean acronyms (ADK, OCR, CRM, API, STT, TTS)
    r"|[a-zA-Z0-9]+_[a-zA-Z0-9_]+"         # snake_case identifiers (name_resolver, call_engine)
    r"|[a-z]{2,}[A-Z][a-zA-Z0-9]+"         # camelCase identifiers (voiceGate)
    r"|[a-zA-Z0-9]+\.[a-z]{2,4}"           # filenames (vnext.py, history.db)
    r")\b"
)

APPLESCRIPT_CTX = r"""
tell application "System Events"
    set frontApp to first application process whose frontmost is true
    set appName to name of frontApp
    set winTitle to ""
    try
        set winTitle to name of front window of frontApp
    end try
    set fieldText to ""
    try
        set focusedEl to value of attribute "AXFocusedUIElement" of frontApp
        try
            set selTxt to value of attribute "AXSelectedText" of focusedEl
            if selTxt is not missing value and (count of selTxt) > 0 then
                set fieldText to selTxt
            end if
        end try
        if fieldText is "" then
            set valTxt to value of attribute "AXValue" of focusedEl
            if valTxt is not missing value and (class of valTxt is text) then
                if (count of valTxt) > 500 then
                    set fieldText to text -500 thru -1 of valTxt
                else
                    set fieldText to valTxt
                end if
            end if
        end if
    end try
    return appName & " || " & winTitle & " || " & fieldText
end tell
"""


def load_static_vocab(vocab_path: Path = VOCAB_FILE) -> list[str]:
    if not vocab_path.exists():
        return []
    return [
        line.strip()
        for line in vocab_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


_VISION_NS: dict | None = None


def _get_vision() -> dict | None:
    global _VISION_NS
    if _VISION_NS is not None:
        return _VISION_NS
    try:
        import objc

        ns: dict = {}
        objc.loadBundle(
            "Vision",
            bundle_path="/System/Library/Frameworks/Vision.framework",
            module_globals=ns,
            scan_classes=True,
        )
        _VISION_NS = ns
        return _VISION_NS
    except Exception:
        return None


def _run_local_screen_ocr() -> str:
    """100% local in-memory Apple Vision Neural Engine OCR (0 cloud, 0 disk files)."""
    vis = _get_vision()
    if vis is None:
        return ""
    try:
        import Quartz

        bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        # Skip top ~115px (macOS menu bar + Chrome tabs/bookmarks bar) so active page content ranks first
        crop_y = 115.0
        rect = Quartz.CGRectMake(
            bounds.origin.x,
            bounds.origin.y + crop_y,
            bounds.size.width,
            max(100.0, bounds.size.height - crop_y),
        )
        img = Quartz.CGWindowListCreateImage(
            rect,
            Quartz.kCGWindowListOptionOnScreenOnly,
            Quartz.kCGNullWindowID,
            Quartz.kCGWindowImageDefault,
        )
        if img is None:
            return ""
        req = vis["VNRecognizeTextRequest"].alloc().init()
        req.setRecognitionLevel_(0)  # Accurate Neural Engine path
        req.setUsesLanguageCorrection_(True)
        handler = vis["VNImageRequestHandler"].alloc().initWithCGImage_options_(img, {})
        if not handler.performRequests_error_([req], None):
            return ""
        obs = req.results() or []
        lines: list[str] = []
        for o in obs:
            cands = o.topCandidates_(1)
            if cands and len(cands) > 0:
                lines.append(str(cands[0].string()))
        return "\n".join(lines)
    except Exception:
        return ""


def get_screen_context_terms(max_terms: int = 45, use_ocr: bool = True) -> list[str]:
    """
    Capture unique names & technical terms from the active macOS screen.
    Combines Accessibility window/field text + 100% local Apple Vision OCR.
    Recomputed fresh per recording so context NEVER grows unbounded.
    """
    chunks: list[str] = []
    try:
        res = subprocess.run(
            ["osascript", "-e", APPLESCRIPT_CTX],
            capture_output=True,
            text=True,
            timeout=0.35,
        )
        if res.stdout:
            chunks.append(res.stdout.strip())
    except Exception:
        pass

    if use_ocr:
        ocr_txt = _run_local_screen_ocr()
        if ocr_txt:
            chunks.append(ocr_txt)

    raw = "\n".join(chunks)
    if not raw:
        return []

    seen: set[str] = set()
    terms: list[str] = []
    for m in TERM_RE.findall(raw):
        if m in STOPWORDS or len(m) > 36:
            continue
        low = m.lower()
        if low in seen:
            continue
        seen.add(low)
        terms.append(m)
        if len(terms) >= max_terms:
            break
    return terms


def build_whisper_prompt(include_screen: bool = True, max_total_terms: int = 50) -> str | None:
    """
    Build a concise Whisper initial_prompt combining live screen terms (highest priority)
    + your static vocab.txt list. Kept compact so Whisper stays fast.
    """
    dynamic = get_screen_context_terms(max_terms=35) if include_screen else []
    static = load_static_vocab()

    merged: list[str] = []
    seen: set[str] = set()
    for w in dynamic + static:
        low = w.lower()
        if low in seen:
            continue
        seen.add(low)
        merged.append(w)
        if len(merged) >= max_total_terms:
            break

    if not merged:
        return None
    return "Names and terms: " + ", ".join(merged) + "."
